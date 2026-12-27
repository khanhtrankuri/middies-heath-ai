"""Request-ID, JWT + RBAC, patient scope, per-patient quota and idempotency.

Plain ASGI middleware, like ``request_limits``: rejections happen before the
body is parsed or a model is called. Quota and idempotency state live in RAM
per process; multi-replica deployments need a shared store (e.g. Redis).

Roles: ``patient`` (BN), ``doctor`` (BS), ``nurse`` (ĐD). Auth is off unless
``MEDDIES_API_AUTH_MODE=jwt`` so the local demo keeps working unchanged.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
import uuid
from collections import OrderedDict, deque
from contextvars import ContextVar
from dataclasses import dataclass, field

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .request_limits import _positive

ROLES = frozenset({"patient", "doctor", "nurse"})
STAFF = frozenset({"doctor", "nurse"})
# Endpoint -> (roles allowed, needs a patient scope). Unlisted /api/ paths are denied in JWT mode.
POLICY: dict[str, tuple[frozenset[str], bool]] = {
    "/api/v1/triage": (ROLES, True),
    "/api/v1/consultation": (ROLES, True),
    "/api/v1/rag/search": (STAFF, False),
}
IDEMPOTENT_PATHS = ("/api/v1/triage", "/api/v1/consultation")

_OPAQUE_ID = re.compile(r"[A-Za-z0-9._:-]{8,128}")
_PATIENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_B64URL = re.compile(r"[A-Za-z0-9_-]*")
_MAX_TOKEN_BYTES = 8192

request_id_var: ContextVar[str | None] = ContextVar("meddies_request_id", default=None)


def current_request_id() -> str:
    return request_id_var.get() or "-"


def _state(scope: Scope) -> dict:
    # Starlette's ``request.state`` reads this same dict.
    return scope.setdefault("state", {})


def _headers(scope: Scope, name: bytes) -> list[bytes]:
    return [value for key, value in scope.get("headers", []) if key == name]


def _path(scope: Scope) -> str:
    return scope.get("path", "").rstrip("/") or "/"


async def _reject(scope: Scope, receive: Receive, send: Send, status: int, detail: str,
                  headers: dict[str, str] | None = None) -> None:
    await JSONResponse({"detail": detail}, status_code=status, headers=headers)(scope, receive, send)


# --------------------------------------------------------------------------- Request-ID

class RequestIDMiddleware:
    """Echo a well-formed ``X-Request-ID`` (Caddy sets one) or mint a new one."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        values = _headers(scope, b"x-request-id")
        incoming = values[0].decode("latin-1") if len(values) == 1 else ""
        # The pattern also keeps CR/LF and quotes out of log lines.
        request_id = incoming if _OPAQUE_ID.fullmatch(incoming) else uuid.uuid4().hex
        _state(scope)["request_id"] = request_id
        token = request_id_var.set(request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.reset(token)


# --------------------------------------------------------------------------- JWT

class TokenError(ValueError):
    """The bearer token is malformed, unsigned, expired or not for this API."""


def _b64decode(segment: str) -> bytes:
    if not _B64URL.fullmatch(segment):
        raise TokenError("malformed token")
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def sign_hs256(claims: dict, secret: bytes) -> str:
    """Issue an HS256 JWT. For tests and ``scripts/issue_dev_token.py`` only."""
    header = _b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64encode(json.dumps(claims, separators=(",", ":")).encode())
    signature = hmac.new(secret, f"{header}.{payload}".encode("ascii"), hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64encode(signature)}"


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def verify_hs256(token: str, secret: bytes, *, issuer: str, audience: str,
                 leeway: int = 30, now: float | None = None) -> dict:
    """Verify an HS256 JWT. Only HS256 is accepted, so ``alg: none`` and
    algorithm-confusion tokens fail; ``exp`` is mandatory."""
    if len(token) > _MAX_TOKEN_BYTES:
        raise TokenError("token too large")
    parts = token.split(".")
    if len(parts) != 3:
        raise TokenError("malformed token")
    try:
        header = json.loads(_b64decode(parts[0]))
        signature = _b64decode(parts[2])
    except ValueError as error:
        raise TokenError("malformed token") from error
    if not isinstance(header, dict) or header.get("alg") != "HS256" or "crit" in header:
        raise TokenError("unsupported token algorithm")
    expected = hmac.new(secret, f"{parts[0]}.{parts[1]}".encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise TokenError("bad signature")
    try:
        claims = json.loads(_b64decode(parts[1]))
    except ValueError as error:
        raise TokenError("malformed token") from error
    if not isinstance(claims, dict):
        raise TokenError("malformed claims")

    now = time.time() if now is None else now
    exp = claims.get("exp")
    if not _number(exp) or now > exp + leeway:
        raise TokenError("token expired")
    nbf = claims.get("nbf")
    if nbf is not None and (not _number(nbf) or now + leeway < nbf):
        raise TokenError("token not yet valid")
    if claims.get("iss") != issuer:
        raise TokenError("wrong issuer")
    aud = claims.get("aud")
    if not (aud == audience or (isinstance(aud, list) and audience in aud)):
        raise TokenError("wrong audience")
    return claims


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    patient_id: str | None = None                             # a patient's own record
    patient_ids: frozenset[str] = field(default_factory=frozenset)  # staff care assignments


def principal_from_claims(claims: dict) -> Principal:
    subject, role = claims.get("sub"), claims.get("role")
    if not isinstance(subject, str) or not 0 < len(subject) <= 256:
        raise TokenError("missing subject")
    if role not in ROLES:
        raise TokenError("unknown role")
    if role == "patient":
        patient_id = claims.get("patient_id")
        if not isinstance(patient_id, str) or not _PATIENT_ID.fullmatch(patient_id):
            raise TokenError("patient token without patient_id")
        return Principal(subject, role, patient_id=patient_id)
    assigned = claims.get("patient_ids", [])
    if not isinstance(assigned, list) or len(assigned) > 1000 or not all(
            isinstance(item, str) and _PATIENT_ID.fullmatch(item) for item in assigned):
        raise TokenError("malformed patient_ids")
    return Principal(subject, role, patient_ids=frozenset(assigned))


class AuthMiddleware:
    """JWT bearer auth, role check per endpoint, and patient-scope resolution.

    Sets ``request.state.principal`` and ``request.state.patient_id``. A patient
    is always scoped to the ``patient_id`` in their token; staff must name the
    patient in ``X-Patient-ID`` and that patient must be in their ``patient_ids``.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.mode = os.getenv("MEDDIES_API_AUTH_MODE", "disabled").strip().lower()
        if self.mode not in {"disabled", "jwt"}:
            raise ValueError("MEDDIES_API_AUTH_MODE must be 'disabled' or 'jwt'")
        if self.mode == "jwt":
            secret = os.getenv("MEDDIES_JWT_SECRET", "").encode()
            if len(secret) < 32:
                raise ValueError("MEDDIES_JWT_SECRET must be at least 32 bytes when auth is on")
            self.secret = secret
            self.issuer = os.getenv("MEDDIES_JWT_ISSUER", "meddies-auth")
            self.audience = os.getenv("MEDDIES_JWT_AUDIENCE", "meddies-api")
            self.leeway = int(os.getenv("MEDDIES_JWT_LEEWAY_SECONDS", "30"))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = _state(scope)
        state["principal"] = None
        state["patient_id"] = None
        path = _path(scope)
        policy = POLICY.get(path)
        if self.mode == "disabled" or scope.get("method") == "OPTIONS" or (
                policy is None and not path.startswith("/api/")):
            await self.app(scope, receive, send)
            return
        if policy is None:
            await _reject(scope, receive, send, 403, "No access policy for this endpoint")
            return

        challenge = 'Bearer realm="meddies-api"'
        values = _headers(scope, b"authorization")
        if not values:
            await _reject(scope, receive, send, 401, "Authentication required", {"WWW-Authenticate": challenge})
            return
        scheme, _, token = values[0].decode("latin-1").partition(" ")
        try:
            if len(values) != 1 or scheme.lower() != "bearer" or not token:
                raise TokenError("malformed authorization header")
            principal = principal_from_claims(verify_hs256(
                token.strip(), self.secret, issuer=self.issuer, audience=self.audience, leeway=self.leeway))
        except TokenError:
            # Same answer for every failure: do not tell a caller which check failed.
            await _reject(scope, receive, send, 401, "Invalid or expired token",
                          {"WWW-Authenticate": challenge + ', error="invalid_token"'})
            return

        roles, patient_scoped = policy
        if principal.role not in roles:
            await _reject(scope, receive, send, 403, "Role is not permitted for this endpoint")
            return

        patient_id = None
        if patient_scoped:
            requested = _headers(scope, b"x-patient-id")
            if len(requested) > 1:
                await _reject(scope, receive, send, 400, "Duplicate X-Patient-ID header")
                return
            wanted = requested[0].decode("latin-1") if requested else None
            if principal.role == "patient":
                if wanted is not None and wanted != principal.patient_id:
                    await _reject(scope, receive, send, 403, "Patients can only act on their own record")
                    return
                patient_id = principal.patient_id
            elif wanted is None:
                await _reject(scope, receive, send, 400, "X-Patient-ID header is required for staff")
                return
            elif wanted not in principal.patient_ids:
                await _reject(scope, receive, send, 403, "Patient is not assigned to this account")
                return
            else:
                patient_id = wanted

        state["principal"] = principal
        state["patient_id"] = patient_id
        await self.app(scope, receive, send)


# --------------------------------------------------------------------------- Per-patient quota

class PatientQuotaMiddleware:
    """Sliding-window quota per (patient_id, endpoint), on top of the per-IP one.

    Only active when auth resolved a patient, so staff on a shared hospital IP
    do not exhaust each other's budget, and one patient cannot burn the model
    budget by switching networks.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.window = _positive("MEDDIES_RATE_WINDOW_SECONDS", 60)
        self.max_patients = _positive("MEDDIES_RATE_MAX_PATIENTS", 4096)
        self.limits = {
            "/api/v1/triage": _positive("MEDDIES_RATE_PATIENT_TRIAGE", 60),
            "/api/v1/consultation": _positive("MEDDIES_RATE_PATIENT_CONSULTATION", 10),
        }
        self.hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()

    def _admit(self, patient_id: str, path: str) -> int:
        now = time.monotonic()
        cutoff = now - self.window
        while self.hits and next(iter(self.hits.values()))[-1] <= cutoff:
            self.hits.popitem(last=False)
        key = (patient_id, path)
        hits = self.hits.get(key, deque())
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self.limits[path]:
            return max(1, math.ceil(hits[0] + self.window - now))
        if key not in self.hits and len(self.hits) >= self.max_patients:
            return self.window
        hits.append(now)
        self.hits[key] = hits
        self.hits.move_to_end(key)
        return 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = _path(scope)
        patient_id = _state(scope).get("patient_id") if scope["type"] == "http" else None
        if not patient_id or scope.get("method") != "POST" or path not in self.limits:
            await self.app(scope, receive, send)
            return
        retry = self._admit(patient_id, path)
        if retry:
            await _reject(scope, receive, send, 429, "Patient request quota exceeded", {"Retry-After": str(retry)})
            return
        await self.app(scope, receive, send)


# --------------------------------------------------------------------------- Idempotency-Key

@dataclass
class _Stored:
    fingerprint: str
    created: float
    status: int | None = None        # None while the first request is still running
    content_type: bytes = b"application/json"
    body: bytes = b""


class IdempotencyMiddleware:
    """Replay the stored response when a client retries with the same key.

    Keys are scoped to the caller (JWT subject, else client IP) and endpoint.
    Same key + different body or patient -> 422; same key still running -> 409.
    5xx, 408 and 429 answers are not stored, so a retry runs again.
    """

    _NOT_STORED = frozenset({408, 409, 429})

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.ttl = _positive("MEDDIES_IDEMPOTENCY_TTL_SECONDS", 3600)
        self.max_keys = _positive("MEDDIES_IDEMPOTENCY_MAX_KEYS", 1024)
        self.store: OrderedDict[tuple[str, str, str], _Stored] = OrderedDict()

    def _purge(self, now: float) -> None:
        while self.store:
            entry = next(iter(self.store.values()))
            if entry.created > now - self.ttl or entry.status is None:
                break
            self.store.popitem(last=False)

    def _make_room(self) -> bool:
        if len(self.store) < self.max_keys:
            return True
        for key, entry in self.store.items():  # oldest finished entry goes first
            if entry.status is not None:
                del self.store[key]
                return True
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = _path(scope)
        if scope["type"] != "http" or scope.get("method") != "POST" or path not in IDEMPOTENT_PATHS:
            await self.app(scope, receive, send)
            return
        values = _headers(scope, b"idempotency-key")
        if not values:
            await self.app(scope, receive, send)
            return
        raw = values[0].decode("latin-1")
        if len(values) != 1 or not _OPAQUE_ID.fullmatch(raw):
            await _reject(scope, receive, send, 400, "Idempotency-Key must be 8-128 characters of [A-Za-z0-9._:-]")
            return

        # RequestLimitsMiddleware (outer) already capped the body size and read time.
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break

        state = _state(scope)
        principal = state.get("principal")
        owner = f"sub:{principal.subject}" if principal else f"ip:{(scope.get('client') or ('unknown', 0))[0]}"
        key = (owner, path, raw)
        fingerprint = hashlib.sha256(str(state.get("patient_id")).encode() + b"\0" + bytes(body)).hexdigest()

        now = time.monotonic()
        self._purge(now)
        entry = self.store.get(key)
        if entry is not None:
            if entry.fingerprint != fingerprint:
                await _reject(scope, receive, send, 422, "Idempotency-Key was already used with a different request")
            elif entry.status is None:
                await _reject(scope, receive, send, 409, "A request with this Idempotency-Key is still in progress",
                              {"Retry-After": "1"})
            else:
                await send({"type": "http.response.start", "status": entry.status, "headers": [
                    (b"content-type", entry.content_type),
                    (b"content-length", str(len(entry.body)).encode()),
                    (b"idempotent-replayed", b"true"),
                ]})
                await send({"type": "http.response.body", "body": entry.body})
            return
        if not self._make_room():
            await _reject(scope, receive, send, 503, "Service is busy", {"Retry-After": "1"})
            return
        entry = _Stored(fingerprint, now)
        self.store[key] = entry

        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        status: int | None = None
        content_type = b"application/json"
        chunks: list[bytes] = []

        async def capture(message: Message) -> None:
            nonlocal status, content_type
            if message["type"] == "http.response.start":
                status = message["status"]
                for name, value in message.get("headers", []):
                    if name.lower() == b"content-type":
                        content_type = value
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, replay, capture)
        finally:
            if status is not None and status < 500 and status not in self._NOT_STORED:
                entry.status, entry.content_type, entry.body = status, content_type, b"".join(chunks)
            else:
                self.store.pop(key, None)

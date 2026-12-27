import time

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.request_limits import RequestLimitsMiddleware
from app.security import (
    AuthMiddleware,
    IdempotencyMiddleware,
    PatientQuotaMiddleware,
    RequestIDMiddleware,
    TokenError,
    sign_hs256,
    verify_hs256,
)

SECRET = "s" * 40
TRIAGE, CONSULT, RAG = "/api/v1/triage", "/api/v1/consultation", "/api/v1/rag/search"


def token(role="patient", secret=SECRET, **overrides):
    claims = {"sub": f"user-{role}", "role": role, "iss": "meddies-auth", "aud": "meddies-api",
              "exp": int(time.time()) + 600}
    if role == "patient":
        claims["patient_id"] = "BN001"
    else:
        claims["patient_ids"] = ["BN001", "BN002"]
    claims.update(overrides)
    claims = {key: value for key, value in claims.items() if value is not None}
    return sign_hs256(claims, secret.encode())


def bearer(role="patient", **overrides):
    return {"Authorization": f"Bearer {token(role, **overrides)}"}


def build(monkeypatch, auth="jwt", **settings):
    monkeypatch.setenv("MEDDIES_API_AUTH_MODE", auth)
    monkeypatch.setenv("MEDDIES_JWT_SECRET", SECRET)
    for name, value in settings.items():
        monkeypatch.setenv(f"MEDDIES_{name}", str(value))
    api = FastAPI()
    calls = []

    async def endpoint(request: Request):
        calls.append(await request.body())
        principal = request.state.principal
        return {"n": len(calls), "patient_id": request.state.patient_id,
                "role": principal.role if principal else None, "request_id": request.state.request_id}

    for path in (TRIAGE, CONSULT, RAG, "/api/v1/unlisted"):
        api.post(path)(endpoint)
    api.get("/health")(endpoint)
    # Same order as app.main.
    api.add_middleware(PatientQuotaMiddleware)
    api.add_middleware(IdempotencyMiddleware)
    api.add_middleware(AuthMiddleware)
    api.add_middleware(RequestLimitsMiddleware)
    api.add_middleware(RequestIDMiddleware)
    return TestClient(api), calls


# ---------------------------------------------------------------- Request-ID

def test_request_id_is_minted_or_echoed(monkeypatch):
    client, _ = build(monkeypatch, auth="disabled")
    minted = client.post(TRIAGE, json={})
    assert len(minted.headers["x-request-id"]) == 32
    assert minted.json()["request_id"] == minted.headers["x-request-id"]
    echoed = client.post(TRIAGE, json={}, headers={"X-Request-ID": "caddy-req-1234"})
    assert echoed.headers["x-request-id"] == "caddy-req-1234"


def test_request_id_rejects_unsafe_values(monkeypatch):
    client, _ = build(monkeypatch, auth="disabled")
    response = client.post(TRIAGE, json={}, headers={"X-Request-ID": "bad id\"; drop"})
    assert response.headers["x-request-id"] != "bad id\"; drop"
    # Rejections from inner middleware carry an ID too.
    client, _ = build(monkeypatch)
    assert "x-request-id" in client.post(TRIAGE, json={}).headers


# ---------------------------------------------------------------- JWT

def test_verify_rejects_tampering_alg_none_and_expiry():
    good = token()
    assert verify_hs256(good, SECRET.encode(), issuer="meddies-auth", audience="meddies-api")["role"] == "patient"
    header, payload, signature = good.split(".")
    forged_payload = token(role="doctor").split(".")[1]
    bad = [
        f"{header}.{forged_payload}.{signature}",                      # payload swapped
        token(secret="x" * 40),                                        # wrong key
        "eyJhbGciOiJub25lIn0." + payload + ".",                        # alg: none
        token(exp=int(time.time()) - 120),                             # expired past leeway
        token(exp=None),                                               # exp missing
        token(aud="other-api"),
        token(iss="someone-else"),
        token(nbf=int(time.time()) + 600),
        "not-a-jwt",
    ]
    for candidate in bad:
        with pytest.raises(TokenError):
            verify_hs256(candidate, SECRET.encode(), issuer="meddies-auth", audience="meddies-api")


def test_jwt_mode_requires_strong_secret(monkeypatch):
    monkeypatch.setenv("MEDDIES_API_AUTH_MODE", "jwt")
    monkeypatch.setenv("MEDDIES_JWT_SECRET", "short")
    with pytest.raises(ValueError):
        AuthMiddleware(lambda *args: None)
    monkeypatch.setenv("MEDDIES_API_AUTH_MODE", "maybe")
    with pytest.raises(ValueError):
        AuthMiddleware(lambda *args: None)


def test_missing_or_invalid_token_is_401_before_handler(monkeypatch):
    client, calls = build(monkeypatch)
    missing = client.post(CONSULT, json={})
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"].startswith("Bearer")
    assert client.post(CONSULT, json={}, headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401
    assert client.post(CONSULT, json={}, headers={"Authorization": f"Basic {token()}"}).status_code == 401
    assert client.post(CONSULT, json={}, headers=bearer(role="admin")).status_code == 401
    assert client.get("/health").status_code == 200
    assert calls == [b""]  # only /health ran


def test_disabled_mode_keeps_anonymous_access(monkeypatch):
    client, _ = build(monkeypatch, auth="disabled")
    response = client.post(CONSULT, json={}, headers={"X-Patient-ID": "BN999"})
    assert response.status_code == 200
    assert response.json()["patient_id"] is None  # client-chosen IDs are ignored without auth


# ---------------------------------------------------------------- RBAC + patient scope

def test_role_policy(monkeypatch):
    client, _ = build(monkeypatch)
    assert client.post(RAG, json={}, headers=bearer("patient")).status_code == 403
    assert client.post(RAG, json={}, headers=bearer("doctor")).status_code == 200
    assert client.post(RAG, json={}, headers=bearer("nurse")).status_code == 200
    # Unknown /api/ routes are denied by default rather than left open.
    assert client.post("/api/v1/unlisted", json={}, headers=bearer("doctor")).status_code == 403


def test_patient_is_pinned_to_own_record(monkeypatch):
    client, _ = build(monkeypatch)
    own = client.post(CONSULT, json={}, headers=bearer("patient"))
    assert own.json()["patient_id"] == "BN001" and own.json()["role"] == "patient"
    same = client.post(CONSULT, json={}, headers={**bearer("patient"), "X-Patient-ID": "BN001"})
    assert same.status_code == 200
    other = client.post(CONSULT, json={}, headers={**bearer("patient"), "X-Patient-ID": "BN002"})
    assert other.status_code == 403
    assert client.post(CONSULT, json={}, headers=bearer("patient", patient_id=None)).status_code == 401


@pytest.mark.parametrize("role", ["doctor", "nurse"])
def test_staff_need_an_assigned_patient(monkeypatch, role):
    client, _ = build(monkeypatch)
    assert client.post(TRIAGE, json={}, headers=bearer(role)).status_code == 400
    assigned = client.post(TRIAGE, json={}, headers={**bearer(role), "X-Patient-ID": "BN002"})
    assert assigned.status_code == 200 and assigned.json()["patient_id"] == "BN002"
    stranger = client.post(TRIAGE, json={}, headers={**bearer(role), "X-Patient-ID": "BN777"})
    assert stranger.status_code == 403


# ---------------------------------------------------------------- Per-patient quota

def test_patient_quota_follows_the_patient_not_the_ip(monkeypatch):
    client, calls = build(monkeypatch, RATE_PATIENT_CONSULTATION=2)
    for _ in range(2):
        assert client.post(CONSULT, json={}, headers=bearer("patient")).status_code == 200
    blocked = client.post(CONSULT, json={}, headers=bearer("patient"))
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["retry-after"]) <= 60
    # A doctor working on another patient from the same IP is unaffected.
    other = client.post(CONSULT, json={}, headers={**bearer("doctor"), "X-Patient-ID": "BN002"})
    assert other.status_code == 200
    # Staff acting on the exhausted patient hit the same budget.
    same = client.post(CONSULT, json={}, headers={**bearer("doctor"), "X-Patient-ID": "BN001"})
    assert same.status_code == 429
    assert len(calls) == 3


# ---------------------------------------------------------------- Idempotency-Key

def test_idempotent_retry_replays_without_rerunning(monkeypatch):
    client, calls = build(monkeypatch)
    headers = {**bearer("patient"), "Idempotency-Key": "retry-key-0001"}
    first = client.post(CONSULT, json={"q": 1}, headers=headers)
    second = client.post(CONSULT, json={"q": 1}, headers=headers)
    assert first.status_code == second.status_code == 200
    assert second.json()["n"] == first.json()["n"] == 1
    assert second.headers["idempotent-replayed"] == "true"
    assert "idempotent-replayed" not in first.headers
    assert second.headers["x-request-id"] != first.headers["x-request-id"]
    assert len(calls) == 1


def test_idempotency_key_reuse_with_other_body_or_patient(monkeypatch):
    client, calls = build(monkeypatch)
    key = {"Idempotency-Key": "shared-key-0001"}
    assert client.post(TRIAGE, json={"a": 1}, headers={**bearer("doctor"), "X-Patient-ID": "BN001", **key}).status_code == 200
    assert client.post(TRIAGE, json={"a": 2}, headers={**bearer("doctor"), "X-Patient-ID": "BN001", **key}).status_code == 422
    assert client.post(TRIAGE, json={"a": 1}, headers={**bearer("doctor"), "X-Patient-ID": "BN002", **key}).status_code == 422
    # Keys are per caller: another subject may use the same string.
    assert client.post(TRIAGE, json={"a": 2}, headers={**bearer("patient"), **key}).status_code == 200
    assert len(calls) == 2


def test_idempotency_rejects_malformed_keys_and_skips_quota_on_replay(monkeypatch):
    client, calls = build(monkeypatch, RATE_PATIENT_CONSULTATION=1)
    assert client.post(CONSULT, json={}, headers={**bearer(), "Idempotency-Key": "short"}).status_code == 400
    headers = {**bearer(), "Idempotency-Key": "once-only-0001"}
    assert client.post(CONSULT, json={}, headers=headers).status_code == 200
    assert client.post(CONSULT, json={}, headers=headers).status_code == 200  # replay, quota untouched
    assert client.post(CONSULT, json={}, headers=bearer()).status_code == 429
    assert len(calls) == 1


def test_failed_requests_are_not_stored(monkeypatch):
    monkeypatch.setenv("MEDDIES_API_AUTH_MODE", "disabled")
    api = FastAPI()
    attempts = []

    @api.post(CONSULT)
    async def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            from fastapi import HTTPException
            raise HTTPException(503, "busy")
        return {"ok": True}

    api.add_middleware(IdempotencyMiddleware)
    client = TestClient(api)
    headers = {"Idempotency-Key": "flaky-key-0001"}
    assert client.post(CONSULT, json={}, headers=headers).status_code == 503
    assert client.post(CONSULT, json={}, headers=headers).status_code == 200
    assert len(attempts) == 2


def test_app_exposes_security_headers_to_browsers():
    from app.main import app
    client = TestClient(app)
    preflight = client.options(CONSULT, headers={
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,idempotency-key,x-patient-id",
    })
    assert preflight.status_code == 200
    assert "x-request-id" in preflight.headers
    response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert "x-request-id" in response.headers["access-control-expose-headers"].lower()

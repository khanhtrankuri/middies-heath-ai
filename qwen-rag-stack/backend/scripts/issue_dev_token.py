"""Issue a short-lived HS256 test token for MEDDIES_API_AUTH_MODE=jwt.

For local testing only: production tokens should come from the hospital
identity provider, signed with a secret that never leaves the server.

    python scripts/issue_dev_token.py --role patient --patient-id BN001
    python scripts/issue_dev_token.py --role doctor --patient-ids BN001,BN002
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from app.security import ROLES, principal_from_claims, sign_hs256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=sorted(ROLES), required=True)
    parser.add_argument("--sub", help="Subject; defaults to dev-<role>")
    parser.add_argument("--patient-id", help="Required for --role patient")
    parser.add_argument("--patient-ids", default="", help="Comma-separated care assignments for staff")
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()

    secret = os.getenv("MEDDIES_JWT_SECRET", "").encode()
    if len(secret) < 32:
        print("Set MEDDIES_JWT_SECRET (>= 32 bytes) to the same value as the backend.", file=sys.stderr)
        return 2
    claims = {
        "sub": args.sub or f"dev-{args.role}",
        "role": args.role,
        "iss": os.getenv("MEDDIES_JWT_ISSUER", "meddies-auth"),
        "aud": os.getenv("MEDDIES_JWT_AUDIENCE", "meddies-api"),
        "iat": int(time.time()),
        "exp": int(time.time()) + args.minutes * 60,
    }
    if args.role == "patient":
        claims["patient_id"] = args.patient_id
    else:
        claims["patient_ids"] = [item.strip() for item in args.patient_ids.split(",") if item.strip()]
    principal_from_claims(claims)  # fail here, not at the API, on bad claims
    print(sign_hs256(claims, secret))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

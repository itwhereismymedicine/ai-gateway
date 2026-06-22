"""
Verifies the Firebase ID token the Android app already obtains from Firebase
Auth (see SignInActivity.kt) on every request. Mirrors the
FIREBASE_SERVICE_ACCOUNT-as-env-var convention used by
supabase/functions/push-otp so credentials are configured the same way
across both backend pieces.
"""
from __future__ import annotations

import json
import os

import firebase_admin
from fastapi import HTTPException, Request
from firebase_admin import auth, credentials

_app: firebase_admin.App | None = None


def _firebase_app() -> firebase_admin.App:
    global _app
    if _app is not None:
        return _app

    raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT", "")
    if not raw:
        raise RuntimeError("FIREBASE_SERVICE_ACCOUNT env var is not set")
    cred = credentials.Certificate(json.loads(raw))
    _app = firebase_admin.initialize_app(cred)
    return _app


def require_firebase_user(request: Request) -> str:
    """FastAPI dependency: returns the caller's Firebase uid, or raises 401."""
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")

    token = header[7:]
    try:
        decoded = auth.verify_id_token(token, app=_firebase_app())
    except Exception as exc:  # noqa: BLE001 - any verification failure -> 401
        raise HTTPException(status_code=401, detail=f"Invalid token: {exc}") from exc

    return decoded["uid"]

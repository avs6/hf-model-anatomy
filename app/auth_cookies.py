# app/auth_cookies.py
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from functools import lru_cache
from typing import Any, Dict, Optional

import streamlit as st
import extra_streamlit_components as stx

COOKIE_NAME = "hfma_auth"


def _get_cookie_secret() -> Optional[str]:
    """
    Secret used to HMAC-sign the auth cookie.
    Priority:
      1) st.secrets["cookie_secret"]
      2) env HFMA_COOKIE_SECRET
    """
    try:
        v = st.secrets.get("cookie_secret")  # type: ignore[attr-defined]
        if isinstance(v, str) and v.strip():
            return v.strip()
    except Exception:
        pass

    v2 = os.environ.get("HFMA_COOKIE_SECRET", "")
    if v2.strip():
        return v2.strip()

    return None


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("utf-8").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode((s + pad).encode("utf-8"))


def _sign(data: bytes, secret: str) -> str:
    sig = hmac.new(secret.encode("utf-8"), data, hashlib.sha256).digest()
    return _b64url_encode(sig)


def _encode_token(payload: Dict[str, Any], *, max_age_seconds: int) -> str:
    secret = _get_cookie_secret()
    if not secret:
        raise RuntimeError(
            "Missing cookie_secret. Set st.secrets['cookie_secret'] (recommended) "
            "or env HFMA_COOKIE_SECRET."
        )

    now = int(time.time())
    body = dict(payload)
    body["iat"] = now
    body["exp"] = now + int(max_age_seconds)

    data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    data_b64 = _b64url_encode(data)
    sig = _sign(data_b64.encode("utf-8"), secret)
    return f"{data_b64}.{sig}"


def _decode_token(token: str) -> Optional[Dict[str, Any]]:
    secret = _get_cookie_secret()
    if not secret:
        # If there's no secret, we cannot trust any cookie. Treat as missing.
        return None

    if not token or "." not in token:
        return None

    data_b64, sig = token.split(".", 1)
    expected = _sign(data_b64.encode("utf-8"), secret)
    if not hmac.compare_digest(expected, sig):
        return None

    try:
        data = _b64url_decode(data_b64)
        payload = json.loads(data.decode("utf-8"))
    except Exception:
        return None

    # exp check
    try:
        exp = int(payload.get("exp", 0))
        if exp and int(time.time()) > exp:
            return None
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None

    return payload


@lru_cache(maxsize=1)
def _cookie_manager() -> stx.CookieManager:
    """
    CRITICAL:
    - Must only instantiate CookieManager ONCE per process/run, otherwise Streamlit will
      raise DuplicateElementKey for the component key.
    - Do NOT store this in st.session_state (will cause 'cannot be modified' errors).
    """
    return stx.CookieManager(key="hfma_cookie_manager")


def get_auth_cookie() -> Optional[Dict[str, Any]]:
    cm = _cookie_manager()
    raw = cm.get(COOKIE_NAME)
    if not raw:
        return None
    payload = _decode_token(str(raw))
    if not payload:
        return None
    return payload


def set_auth_cookie(payload: Dict[str, Any], *, max_age_seconds: int = 7 * 24 * 3600) -> None:
    cm = _cookie_manager()
    token = _encode_token(dict(payload), max_age_seconds=int(max_age_seconds))
    cm.set(COOKIE_NAME, token, max_age=int(max_age_seconds))


def clear_auth_cookie() -> None:
    cm = _cookie_manager()
    cm.delete(COOKIE_NAME)

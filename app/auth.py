"""Local lecturer authentication & session management (stdlib PBKDF2-HMAC-SHA256).

Zero external dependencies:
- Passwords hashed with PBKDF2-HMAC-SHA256 (260,000 iterations) + 16-byte random salt.
- Session tokens generated via secrets.token_urlsafe(32), stored hashed (SHA-256) in SQLite.
- Constant-time hash comparison via hmac.compare_digest.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

SESSION_COOKIE_NAME = "coema_session"
SESSION_TTL_DAYS = 7
_PBKDF2_ITERATIONS = 260_000
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def validate_signup_input(full_name: str, email: str, password: str) -> str | None:
    """Return an error message if signup fields are invalid, else None."""
    if len((full_name or "").strip()) < 2:
        return "Full name must be at least 2 characters."
    norm_email = normalize_email(email)
    if not _EMAIL_RE.match(norm_email):
        return "Please enter a valid email address."
    if len(password or "") < 8:
        return "Password must be at least 8 characters long."
    if len(password or "") > 128:
        return "Password must be at most 128 characters."
    return None


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2 hash using constant-time comparison."""
    try:
        scheme, iters_s, salt_hex, dk_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_session_token() -> tuple[str, str, str]:
    """Return (raw_token_for_cookie, sha256_token_hash_for_db, expires_at_iso)."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    expires_at = (datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)).isoformat()
    return raw_token, token_hash, expires_at


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()


def is_session_expired(expires_at_iso: str) -> bool:
    try:
        exp = datetime.fromisoformat(expires_at_iso)
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= exp
    except Exception:
        return True


def public_user_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row.get("role", "examiner"),
    }

import uuid
from datetime import datetime, timedelta, timezone
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError
from backend.config import get_settings

_ph = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4)


def hash_password(plain_password: str) -> str:
    return _ph.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    try:
        return _ph.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_access_token(
    *,
    subject: str,
    role: str,
    portal_scope: str,
    expires_minutes: int | None = None,
) -> tuple[str, str, datetime]:
    """
    Creates a signed JWT with an explicit portal_scope ("user" or "admin")
    so tokens issued on the user portal cannot authenticate admin endpoints.
    """
    settings = get_settings()
    ttl = expires_minutes or (
        settings.ADMIN_TOKEN_EXPIRE_MINUTES if portal_scope == "admin" else settings.ACCESS_TOKEN_EXPIRE_MINUTES
    )
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=ttl)
    jti = uuid.uuid4().hex

    payload = {
        "sub": subject,
        "role": role,
        "scope": portal_scope,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    return token, jti, exp


def decode_access_token(token: str) -> dict:
    settings = get_settings()
    return jwt.decode(
        token,
        settings.JWT_SECRET_KEY,
        algorithms=[settings.JWT_ALGORITHM],
        options={"require": ["sub", "role", "scope", "jti", "exp"]},
    )
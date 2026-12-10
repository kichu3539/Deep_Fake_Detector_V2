import hashlib
import json
import secrets
from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session
from backend.config import get_settings
from backend.models.user import AuditLog


def _fernet() -> Fernet:
    return Fernet(get_settings().ENCRYPTION_KEY.encode("utf-8"))


def encrypt_secret(plaintext: str) -> str:
    return _fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str) -> str:
    try:
        return _fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Unable to decrypt stored secret with current key.") from exc


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_secure_token(nbytes: int = 32) -> tuple[str, str]:
    """Returns (raw_token, sha256_hash) so raw tokens are never stored in DB."""
    raw = secrets.token_urlsafe(nbytes)
    return raw, sha256_hex(raw.encode("utf-8"))


def write_audit_log(
    db: Session,
    *,
    action: str,
    actor_user_id: str | None = None,
    actor_role: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    ip_address: str | None = None,
    details: dict | None = None,
) -> AuditLog:
    """Appends a tamper-evident hash-chained audit entry."""
    last_entry = db.query(AuditLog).order_by(AuditLog.id.desc()).first()
    prev_hash = last_entry.record_hash if last_entry else ("0" * 64)
    details_str = json.dumps(details or {}, sort_keys=True)

    payload = f"{prev_hash}|{actor_user_id}|{actor_role}|{action}|{resource_type}|{resource_id}|{ip_address}|{details_str}"
    record_hash = sha256_hex(payload.encode("utf-8"))

    entry = AuditLog(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=ip_address,
        details_json=details_str,
        previous_hash=prev_hash,
        record_hash=record_hash,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
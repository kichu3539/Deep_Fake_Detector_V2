import uuid
from dataclasses import dataclass
from pathlib import Path
from fastapi import HTTPException, UploadFile, status
from backend.config import get_settings
from backend.security.encryption import sha256_hex

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

EXECUTABLE_SIGNATURES = (
    b"MZ",              # Windows PE / EXE / DLL
    b"\x7fELF",         # Linux ELF
    b"#!",              # Shell / script shebang
    b"\xca\xfe\xba\xbe",  # Mach-O / Java class
    b"\xcf\xfa\xed\xfe",  # Mach-O 64-bit
    b"PK\x03\x04",      # ZIP / JAR / DOCX archive masquerading as media
)


@dataclass(frozen=True)
class ValidatedUpload:
    original_filename: str
    stored_path: Path
    mime_type: str
    file_size_bytes: int
    file_sha256: str


def _detect_image_mime(header: bytes) -> str | None:
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    return None


def _detect_video_mime(header: bytes) -> str | None:
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in (b"qt  ", b"mqt "):
            return "video/quicktime"
        return "video/mp4"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return "video/x-msvideo"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/x-matroska"
    return None


def _sanitize_filename(name: str | None) -> str:
    base = Path(name or "upload.bin").name
    cleaned = "".join(ch for ch in base if ch.isalnum() or ch in ("-", "_", ".", " "))
    return cleaned[:200] or "upload.bin"


async def validate_and_store_upload(
    file: UploadFile,
    *,
    user_id: str,
    media_type: str,
) -> ValidatedUpload:
    settings = get_settings()
    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()

    if media_type == "image":
        allowed_exts = ALLOWED_IMAGE_EXTS
        max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    elif media_type == "video":
        allowed_exts = ALLOWED_VIDEO_EXTS
        max_bytes = settings.MAX_VIDEO_SIZE_MB * 1024 * 1024
    else:
        raise ValueError("Unsupported media_type.")

    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}.",
        )

    raw_bytes = await file.read(max_bytes + 1)
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = settings.MAX_IMAGE_SIZE_MB if media_type == "image" else settings.MAX_VIDEO_SIZE_MB
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the configured {limit_mb} MB limit.",
        )

    header = raw_bytes[:32]
    for sig in EXECUTABLE_SIGNATURES:
        if header.startswith(sig):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Executable or archive payload detected and blocked.",
            )

    detected_mime = _detect_image_mime(header) if media_type == "image" else _detect_video_mime(header)
    if not detected_mime:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File header does not match a valid {media_type} format.",
        )

    digest = sha256_hex(raw_bytes)
    user_dir = settings.uploads_dir / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    stored_path = user_dir / f"{uuid.uuid4().hex}{ext}"
    stored_path.write_bytes(raw_bytes)

    return ValidatedUpload(
        original_filename=safe_name,
        stored_path=stored_path,
        mime_type=detected_mime,
        file_size_bytes=len(raw_bytes),
        file_sha256=digest,
    )
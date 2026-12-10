import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import cv2
from PIL import ExifTags, Image

METADATA_DISCLAIMER = (
    "File metadata (EXIF, container tags, timestamps, and software fields) can be easily stripped, "
    "re-encoded by platforms, or forged. Metadata findings provide supporting context only and are "
    "not conclusive proof of authenticity or manipulation."
)


def _safe_str(val) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")[:250]
    return str(val)[:250]


def extract_image_metadata(file_path: Path) -> dict:
    stat = file_path.stat()
    meta: dict = {
        "file_size_bytes": stat.st_size,
        "filesystem_modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "format": None,
        "mode": None,
        "width": None,
        "height": None,
        "has_icc_profile": False,
        "exif": {},
        "editing_software_detected": None,
        "disclaimer": METADATA_DISCLAIMER,
    }

    with Image.open(file_path) as img:
        meta["format"] = img.format
        meta["mode"] = img.mode
        meta["width"], meta["height"] = img.size
        meta["has_icc_profile"] = "icc_profile" in img.info

        raw_exif = img.getexif()
        if raw_exif:
            interesting = {
                "Make", "Model", "Software", "DateTime",
                "DateTimeOriginal", "DateTimeDigitized",
                "Artist", "ImageDescription", "Orientation",
            }
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name in interesting:
                    meta["exif"][tag_name] = _safe_str(value)
                elif tag_name == "GPSInfo":
                    meta["exif"]["GPSInfoPresent"] = True

        for key in ("Software", "software", "Creator", "parameters", "prompt"):
            if key in img.info and key not in meta["exif"]:
                meta["exif"][f"chunk_{key}"] = _safe_str(img.info[key])

    software = meta["exif"].get("Software") or meta["exif"].get("chunk_Software") or meta["exif"].get("chunk_software")
    if software:
        meta["editing_software_detected"] = software

    return meta


def extract_video_metadata(file_path: Path) -> dict:
    stat = file_path.stat()
    meta: dict = {
        "file_size_bytes": stat.st_size,
        "filesystem_modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "codec": None,
        "container_format": file_path.suffix.lstrip(".").lower(),
        "duration_seconds": None,
        "fps": None,
        "total_frames": None,
        "width": None,
        "height": None,
        "has_audio_stream": False,
        "encoder_tags": {},
        "disclaimer": METADATA_DISCLAIMER,
    }

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    "-show_streams",
                    str(file_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                probe = json.loads(proc.stdout)
                fmt = probe.get("format", {})
                if fmt.get("duration"):
                    meta["duration_seconds"] = round(float(fmt["duration"]), 3)
                if fmt.get("format_name"):
                    meta["container_format"] = fmt["format_name"]
                if isinstance(fmt.get("tags"), dict):
                    meta["encoder_tags"] = {k: _safe_str(v) for k, v in fmt["tags"].items()}

                for stream in probe.get("streams", []):
                    if stream.get("codec_type") == "video" and not meta["codec"]:
                        meta["codec"] = stream.get("codec_name")
                        meta["width"] = stream.get("width")
                        meta["height"] = stream.get("height")
                        r_fps = stream.get("r_frame_rate", "0/1")
                        if "/" in r_fps:
                            num, den = r_fps.split("/", 1)
                            if float(den) > 0:
                                meta["fps"] = round(float(num) / float(den), 3)
                        if stream.get("nb_frames") and str(stream["nb_frames"]).isdigit():
                            meta["total_frames"] = int(stream["nb_frames"])
                    elif stream.get("codec_type") == "audio":
                        meta["has_audio_stream"] = True
        except Exception:
            pass

    cap = cv2.VideoCapture(str(file_path))
    if cap.isOpened():
        try:
            if not meta["width"]:
                meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if not meta["height"]:
                meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not meta["fps"]:
                fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                meta["fps"] = round(fps_val, 3) if fps_val > 0 else None
            if not meta["total_frames"]:
                fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                meta["total_frames"] = fc if fc > 0 else None
            if not meta["duration_seconds"] and meta["fps"] and meta["total_frames"]:
                meta["duration_seconds"] = round(meta["total_frames"] / meta["fps"], 3)
            if not meta["codec"]:
                fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
                codec_chars = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
                meta["codec"] = codec_chars or "unknown"
        finally:
            cap.release()

    return meta
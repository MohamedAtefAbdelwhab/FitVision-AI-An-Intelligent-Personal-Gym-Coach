"""Short-lived, user-scoped video uploads for live annotated playback."""
from __future__ import annotations

import hmac
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import BACKEND_ROOT, settings

UPLOAD_TTL_SECONDS = 30 * 60
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}$")
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg"}


def upload_directory() -> Path:
    """Resolve the configured temp directory independently of process cwd."""
    configured = Path(settings.upload_temp_dir)
    return (configured if configured.is_absolute() else BACKEND_ROOT / configured).resolve()


def _metadata_path(upload_id: str) -> Path:
    return upload_directory() / f"{upload_id}.live.json"


def _delete(upload_id: str, suffix: str | None) -> None:
    directory = upload_directory()
    _metadata_path(upload_id).unlink(missing_ok=True)
    (directory / f"{upload_id}.live.claim").unlink(missing_ok=True)
    if suffix in VIDEO_SUFFIXES:
        (directory / f"{upload_id}{suffix}").unlink(missing_ok=True)


def cleanup_expired_uploads() -> None:
    """Remove expired, unclaimed videos whenever uploads or sessions arrive."""
    directory = upload_directory()
    if not directory.exists():
        return
    now = time.time()
    for meta_path in directory.glob("*.live.json"):
        upload_id = meta_path.name.removesuffix(".live.json")
        if not UPLOAD_ID.fullmatch(upload_id):
            continue
        if (directory / f"{upload_id}.live.claim").exists():
            continue
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if float(metadata.get("expires_at", 0)) <= now:
                _delete(upload_id, metadata.get("suffix"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            meta_path.unlink(missing_ok=True)


def register_upload(video_path: Path, user_id: str) -> str:
    """Bind an already validated upload to its owner and return an opaque id."""
    upload_id = video_path.stem
    suffix = video_path.suffix.lower()
    directory = upload_directory()
    if (not UPLOAD_ID.fullmatch(upload_id) or suffix not in VIDEO_SUFFIXES
            or video_path.resolve().parent != directory):
        raise ValueError("Could not register this temporary video upload.")
    metadata = {
        "user_id": str(user_id),
        "suffix": suffix,
        "expires_at": time.time() + UPLOAD_TTL_SECONDS,
    }
    path = _metadata_path(upload_id)
    temporary = directory / f"{upload_id}.live.tmp"
    temporary.write_text(json.dumps(metadata), encoding="utf-8")
    temporary.replace(path)
    return upload_id


@dataclass
class UploadClaim:
    """Exclusive live-use claim; closing it removes both metadata and video."""

    upload_id: str
    video_path: Path

    def close(self) -> None:
        _delete(self.upload_id, self.video_path.suffix.lower())


def claim_upload(upload_id: str, user_id: str) -> UploadClaim:
    """Return a valid upload path only to its owner, with one-time use."""
    if not UPLOAD_ID.fullmatch(upload_id):
        raise ValueError("The uploaded video reference is invalid.")
    meta_path = _metadata_path(upload_id)
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("The uploaded video expired or could not be found. Upload it again.") from exc

    suffix = str(metadata.get("suffix", "")).lower()
    if suffix not in VIDEO_SUFFIXES:
        raise ValueError("The uploaded video reference is invalid.")
    if not hmac.compare_digest(str(metadata.get("user_id", "")), str(user_id)):
        raise ValueError("This uploaded video belongs to another user.")
    if float(metadata.get("expires_at", 0)) <= time.time():
        _delete(upload_id, suffix)
        raise ValueError("The uploaded video expired. Upload it again.")

    claim_path = upload_directory() / f"{upload_id}.live.claim"
    try:
        with claim_path.open("x", encoding="utf-8") as claim_file:
            claim_file.write(str(user_id))
    except FileExistsError as exc:
        raise ValueError("This video is already being analyzed.") from exc

    video_path = upload_directory() / f"{upload_id}{suffix}"
    if not video_path.is_file():
        claim_path.unlink(missing_ok=True)
        raise ValueError("The uploaded video expired or could not be found. Upload it again.")
    return UploadClaim(upload_id, video_path)

"""Verification helpers for audio, images, and hashes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AudioInfo:
    ok: bool
    duration_s: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    error: str = ""


@dataclass
class ImageInfo:
    ok: bool
    width: int = 0
    height: int = 0
    is_greyscale: bool = False
    mean_channel_diff: float = 0.0
    error: str = ""


def verify_audio(path: Path) -> AudioInfo:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        dur = float(info.duration or 0.0)
        sr = int(info.samplerate or 0)
        ch = int(info.channels or 0)
        if dur <= 0 or sr <= 0:
            return AudioInfo(ok=False, duration_s=dur, sample_rate=sr, channels=ch, error="zero duration or sample_rate")
        return AudioInfo(ok=True, duration_s=dur, sample_rate=sr, channels=ch)
    except Exception as e:
        return AudioInfo(ok=False, error=f"{type(e).__name__}: {e}")


def verify_image(path: Path, *, check_greyscale: bool = False) -> ImageInfo:
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return ImageInfo(ok=False, width=w, height=h, error="zero image dimensions")
            is_grey = False
            diff = 0.0
            if check_greyscale:
                rgb = im.convert("RGB")
                arr = np.asarray(rgb, dtype=np.float32)
                rg = np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
                gb = np.abs(arr[:, :, 1] - arr[:, :, 2]).mean()
                rb = np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()
                diff = float((rg + gb + rb) / 3.0)
                is_grey = diff < 3.0
            return ImageInfo(ok=True, width=w, height=h, is_greyscale=is_grey, mean_channel_diff=diff)
    except Exception as e:
        return ImageInfo(ok=False, error=f"{type(e).__name__}: {e}")


def image_phash(path: Path) -> str:
    """Compute perceptual hash (hex) for near-duplicate checks."""
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("RGB")))


def phash_distance(h1: str, h2: str) -> int:
    import imagehash

    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


def guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    mapping: dict[str, str] = {
        ".flac": "audio/flac",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".csv": "text/csv",
        ".tsv": "text/tab-separated-values",
        ".json": "application/json",
        ".zip": "application/zip",
        ".parquet": "application/octet-stream",
        ".pth": "application/octet-stream",
        ".pt": "application/octet-stream",
        ".onnx": "application/octet-stream",
        ".safetensors": "application/octet-stream",
    }
    return mapping.get(ext, "application/octet-stream")


def safe_json_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

"""O1 — Organiser data intake (copy, inventory, profile) for event day."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.core.config import Config, sanitize_ntfs_component
from ooty_data.core.log import utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import guess_content_type, sha256_file, verify_audio, verify_image

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TABLE_EXTS = {".csv", ".tsv", ".parquet", ".json", ".xlsx"}


def ingest_organiser_folder(cfg: Config, src_path: Path, *, copy: bool = True) -> dict[str, Any]:
    """Copy (read-only bronze), inventory, and profile an organiser dataset folder."""
    if not src_path.exists():
        raise FileNotFoundError(f"Organiser folder not found: {src_path}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    dest_root = cfg.bronze_dir / "organiser" / ts
    dest_root.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(cfg.manifests_dir / "organiser.parquet")
    ver = extractor_version(cfg.repo_root)

    files = sorted(p for p in src_path.rglob("*") if p.is_file())
    inv: dict[str, int] = {"audio": 0, "image": 0, "table": 0, "other": 0}
    profiles: list[dict[str, Any]] = []

    for f in files:
        rel = f.relative_to(src_path)
        safe_rel = Path(*[sanitize_ntfs_component(part) for part in rel.parts])
        target = dest_root / safe_rel if copy else f
        if copy:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)

        ext = f.suffix.lower()
        cat = "audio" if ext in AUDIO_EXTS else ("image" if ext in IMAGE_EXTS else ("table" if ext in TABLE_EXTS else "other"))
        inv[cat] += 1
        rec: dict[str, Any] = {"path": safe_rel.as_posix(), "category": cat, "bytes": target.stat().st_size}
        dur = sr = w = h = None
        if cat == "audio":
            info = verify_audio(target)
            rec["ok"] = info.ok
            rec["duration_s"] = info.duration_s
            rec["sample_rate"] = info.sample_rate
            dur, sr = info.duration_s, info.sample_rate
        elif cat == "image":
            info = verify_image(target, check_greyscale=True)
            rec["ok"] = info.ok
            rec["width"] = info.width
            rec["height"] = info.height
            rec["is_greyscale"] = info.is_greyscale
            w, h = info.width, info.height
        elif cat == "table":
            try:
                if ext == ".csv":
                    df = pd.read_csv(target, low_memory=False)
                elif ext == ".tsv":
                    df = pd.read_csv(target, sep="\t", low_memory=False)
                elif ext == ".parquet":
                    df = pd.read_parquet(target)
                else:
                    df = pd.DataFrame()
                rec["ok"] = True
                rec["rows"] = len(df)
                rec["cols"] = list(df.columns)
                rec["missing_pct"] = round(float(df.isna().mean().mean() * 100.0), 2) if not df.empty else 0.0
            except Exception as e:
                rec["ok"] = False
                rec["error"] = str(e)
        profiles.append(rec)

        manifest.upsert(
            {
                "source": "organiser",
                "item_id": safe_rel.as_posix(),
                "role": "organiser",
                "split": "none",
                "url": f"file://{f}",
                "local_path": cfg.relative_to_data(target),
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
                "content_type": guess_content_type(target),
                "licence": "organiser terms (keep inside team)",
                "attribution": "Ooty Hacks 2026 organisers",
                "duration_s": dur,
                "sample_rate": sr,
                "width": w,
                "height": h,
                "retrieved_at": utc_now_iso(),
                "status": "ok",
                "extractor_version": ver,
                "extra": {"category": cat},
            }
        )

    manifest.save()
    review_path = cfg.review_dir / "organiser_profile.md"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Organiser Data Profile",
        f"- Ingested: `{utc_now_iso()}`",
        f"- Destination: `{dest_root}`",
        f"- Counts: {inv}",
        "",
    ]
    for p in profiles[:50]:
        lines.append(f"- `{p['path']}` ({p['category']}, {p['bytes']} B, ok={p.get('ok', True)})")
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dest": str(dest_root), "counts": inv, "profiles": profiles, "review": str(review_path)}

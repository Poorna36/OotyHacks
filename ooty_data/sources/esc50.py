"""D2 — ESC-50 environmental sound bank extractor."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import sha256_file, verify_audio
from ooty_data.sources._common import make_client
from ooty_data.sources.base import Item, RunOptions, RunResult

# Category -> (group, role, subgroup) per dataExtraction/sources/D2-esc50.md
ESC50_REGROUP: dict[str, tuple[str, str, str]] = {
    # Animals (targets 0-9) -> probe
    "dog": ("animals", "probe", "mammal"),
    "rooster": ("animals", "probe", "bird_nontarget"),
    "pig": ("animals", "probe", "mammal"),
    "cow": ("animals", "probe", "mammal"),
    "frog": ("animals", "probe", "amphibian"),
    "cat": ("animals", "probe", "mammal"),
    "hen": ("animals", "probe", "bird_nontarget"),
    "insects": ("animals", "probe", "insect"),
    "sheep": ("animals", "probe", "mammal"),
    "crow": ("animals", "probe", "bird_nontarget"),
    # Biological soundscape -> probe (NEVER noise!)
    "crickets": ("biological_soundscape", "probe", "insect_chorus"),
    "chirping_birds": ("biological_soundscape", "probe", "bird_nontarget"),
    # Abiotic / weather -> noise
    "rain": ("abiotic", "noise", "abiotic"),
    "sea_waves": ("abiotic", "noise", "abiotic"),
    "crackling_fire": ("abiotic", "noise", "abiotic"),
    "water_drops": ("abiotic", "noise", "abiotic"),
    "wind": ("abiotic", "noise", "abiotic"),
    "pouring_water": ("abiotic", "noise", "abiotic"),
    "thunderstorm": ("abiotic", "noise", "abiotic"),
    # Human non-speech -> noise
    "crying_baby": ("human", "noise", "human"),
    "sneezing": ("human", "noise", "human"),
    "clapping": ("human", "noise", "human"),
    "breathing": ("human", "noise", "human"),
    "coughing": ("human", "noise", "human"),
    "footsteps": ("human", "noise", "human"),
    "laughing": ("human", "noise", "human"),
    "brushing_teeth": ("human", "noise", "human"),
    "snoring": ("human", "noise", "human"),
    "drinking_sipping": ("human", "noise", "human"),
    # Exterior / machines -> noise (anthrophony)
    "helicopter": ("anthrophony", "noise", "anthrophony"),
    "chainsaw": ("anthrophony", "noise", "anthrophony"),
    "siren": ("anthrophony", "noise", "anthrophony"),
    "car_horn": ("anthrophony", "noise", "anthrophony"),
    "engine": ("anthrophony", "noise", "anthrophony"),
    "train": ("anthrophony", "noise", "anthrophony"),
    "church_bells": ("anthrophony", "noise", "anthrophony"),
    "airplane": ("anthrophony", "noise", "anthrophony"),
    "fireworks": ("anthrophony", "noise", "anthrophony"),
    "hand_saw": ("anthrophony", "noise", "anthrophony"),
    # Interior / domestic -> noise (domestic)
    "door_wood_knock": ("domestic", "noise", "domestic"),
    "mouse_click": ("domestic", "noise", "domestic"),
    "keyboard_typing": ("domestic", "noise", "domestic"),
    "door_wood_creaks": ("domestic", "noise", "domestic"),
    "can_opening": ("domestic", "noise", "domestic"),
    "washing_machine": ("domestic", "noise", "domestic"),
    "vacuum_cleaner": ("domestic", "noise", "domestic"),
    "clock_alarm": ("domestic", "noise", "domestic"),
    "clock_tick": ("domestic", "noise", "domestic"),
    "glass_breaking": ("domestic", "noise", "domestic"),
    "toilet_flush": ("domestic", "noise", "domestic"),
}


def regroup_category(category: str) -> tuple[str, str, str]:
    """Return (group, role, subgroup) for an ESC-50 category name."""
    key = category.strip().lower()
    if key not in ESC50_REGROUP:
        raise ValueError(f"Unknown ESC-50 category: {category!r}")
    return ESC50_REGROUP[key]


def build_regroup_table(meta_csv: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(meta_csv)
    rows: list[dict[str, Any]] = []
    seen = df[["category", "target"]].drop_duplicates().sort_values("target")
    for _, r in seen.iterrows():
        cat = str(r["category"])
        group, role, subgroup = regroup_category(cat)
        rows.append({"category": cat, "target": int(r["target"]), "group": group, "role": role, "subgroup": subgroup})
    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def fetch_metadata(cfg: Config) -> Path:
    log = JsonlLogger(cfg.logs_dir / "metadata.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    url = cfg.sources.get("esc50", {}).get(
        "meta_url",
        "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv",
    )
    dest = cfg.bronze_dir / "esc50" / "meta" / "esc50.csv"
    res = client.download_file(url, dest, state_dir=cfg.state_dir, step="metadata")
    if not res.ok:
        raise RuntimeError(f"ESC-50 metadata download failed: {res.error}")
    return dest


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    meta_csv = cfg.bronze_dir / "esc50" / "meta" / "esc50.csv"
    if not meta_csv.exists():
        # Check inside extracted repo
        cands = list((cfg.bronze_dir / "esc50" / "repo").glob("*/meta/esc50.csv"))
        if cands:
            meta_csv = cands[0]
        else:
            return []
    df = pd.read_csv(meta_csv)
    items: list[Item] = []
    for _, r in df.iterrows():
        fn = str(r["filename"])
        cat = str(r["category"])
        group, role, subgroup = regroup_category(cat)
        items.append(
            Item(
                source="esc50",
                item_id=Path(fn).stem,
                url=cfg.sources.get("esc50", {}).get("archive_url", ""),
                local_path=f"bronze/esc50/audio/{fn}",
                role=role,
                split="none",
                species_raw=cat,
                species_key=cat,
                scientific_name=cat,
                licence="CC-BY-NC-3.0",
                attribution="ESC-50, K. J. Piczak (2015); Freesound uploaders",
                group_id=str(r["src_file"]),
                extra={"fold": int(r["fold"]), "target": int(r["target"]), "group": group, "subgroup": subgroup},
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    res = RunResult()
    if opts.dry_run:
        print(f"[dry-run] esc50: archive (~600 MB) + {len(items) or 2000} clips -> bronze/esc50/")
        res.skipped = len(items)
        return res

    log = JsonlLogger(cfg.logs_dir / "esc50.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    manifest = Manifest(cfg.manifests_dir / "esc50.parquet")
    esc_dir = cfg.bronze_dir / "esc50"
    audio_dir = esc_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    url = cfg.sources.get("esc50", {}).get(
        "archive_url",
        "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
    )
    zip_path = cfg.state_dir / "esc50.zip"
    have_audio = len(list(audio_dir.glob("*.wav"))) >= 2000
    if opts.force or not have_audio:
        dl = client.download_file(url, zip_path, state_dir=cfg.state_dir, step="esc50", force=opts.force, timeout=300)
        if not dl.ok:
            raise RuntimeError(f"ESC-50 archive download failed: {dl.error}")
        meta_csv = esc_dir / "meta" / "esc50.csv"
        meta_csv.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".wav") and "/audio/" in member:
                    target = audio_dir / Path(member).name
                    if opts.force or not target.exists():
                        with zf.open(member) as src, target.open("wb") as dst:
                            dst.write(src.read())
                elif member.endswith("/meta/esc50.csv"):
                    with zf.open(member) as src, meta_csv.open("wb") as dst:
                        dst.write(src.read())

    meta_csv = esc_dir / "meta" / "esc50.csv"
    build_regroup_table(meta_csv, esc_dir / "regroup.csv")

    all_items = items or plan(cfg, manifest)
    if opts.limit is not None:
        all_items = all_items[: opts.limit]
    ver = extractor_version(cfg.repo_root)
    for it in all_items:
        p = cfg.resolve_path(it.local_path)
        info = verify_audio(p)
        status = "ok" if info.ok else "failed"
        manifest.upsert(
            {
                "source": "esc50",
                "item_id": it.item_id,
                "role": it.role,
                "split": it.split,
                "species_raw": it.species_raw,
                "species_key": it.species_key,
                "scientific_name": it.scientific_name,
                "url": it.url,
                "local_path": it.local_path,
                "bytes": p.stat().st_size if p.exists() else 0,
                "sha256": sha256_file(p) if p.exists() else "",
                "content_type": "audio/wav",
                "licence": it.licence,
                "attribution": it.attribution,
                "group_id": it.group_id,
                "duration_s": info.duration_s if info.ok else None,
                "sample_rate": info.sample_rate if info.ok else None,
                "retrieved_at": utc_now_iso(),
                "status": status,
                "error": info.error if not info.ok else None,
                "extractor_version": ver,
                "extra": it.extra,
            }
        )
        res.record(it.role, status, p.stat().st_size if (info.ok and p.exists()) else 0)
    manifest.save()
    return res

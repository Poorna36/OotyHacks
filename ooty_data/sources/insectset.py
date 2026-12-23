"""D11 — InsectSet459 metadata and minimal Parquet-shard FLAC extractor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ooty_data.core.config import Config, sanitize_ntfs_component, sanitize_slug
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import sha256_file, verify_audio
from ooty_data.sources._common import base_manifest_row, normalize_licence, trim_to_flac
from ooty_data.sources.base import Item, RunOptions, RunResult


def fetch_metadata(cfg: Config) -> list[Path]:
    from huggingface_hub import snapshot_download

    repo = cfg.sources.get("insectset", {}).get("hf_repo", "academic-datasets/InsectSet459")
    meta_dir = cfg.bronze_dir / "insectset" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    token = cfg.env("HF_TOKEN") or None
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(meta_dir),
        allow_patterns=["*.csv", "README*"],
        token=token,
    )
    return sorted(meta_dir.glob("*.csv"))


def _select_greedy_shards(plan_json: dict[str, Any], targets: dict[str, int]) -> list[dict[str, Any]]:
    got = {k: 0 for k in targets}
    remaining = list(plan_json.get("shards", []))
    chosen: list[dict[str, Any]] = []
    while remaining and any(got[k] < targets[k] for k in targets):
        best_i, best_score = -1, -1.0
        for i, s in enumerate(remaining):
            gain = sum(
                min(targets[k] - got[k], int(c))
                for k, c in s.get("counts", {}).items()
                if k in targets and got[k] < targets[k]
            )
            if gain <= 0:
                continue
            score = gain / max(float(s.get("bytes", 1)) / 1e6, 1.0)
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        s = remaining.pop(best_i)
        chosen.append(s)
        for k, c in s.get("counts", {}).items():
            if k in targets:
                got[k] += int(c)
    return chosen


def _load_existing_audio_obs_ids(cfg: Config) -> set[str]:
    """Collect iNat/observation IDs already present in AnimalCLAP and GBIF sound plans."""
    obs_ids: set[str] = set()
    ac_meta = cfg.bronze_dir / "animalclap" / "meta" / "all_metadata.csv"
    if ac_meta.exists():
        df = pd.read_csv(ac_meta, usecols=["source_page_url"], dtype=str, low_memory=False)
        for u in df["source_page_url"].dropna():
            if "inaturalist.org/observations/" in u:
                oid = u.rstrip("/").split("/")[-1].split("?")[0]
                if oid.isdigit():
                    obs_ids.add(oid)
    gs_meta = cfg.bronze_dir / "gbif_sound" / "meta" / "occurrences.parquet"
    if gs_meta.exists():
        gdf = pd.read_parquet(gs_meta)
        if "obs_id" in gdf.columns:
            for oid in gdf["obs_id"].dropna():
                s = str(oid).strip()
                if s:
                    obs_ids.add(s)
    return obs_ids


def _extract_obs_id(val: str) -> str:
    s = str(val or "").strip()
    if "observations/" in s:
        s = s.rstrip("/").split("/")[-1].split("?")[0]
    return s if s.isdigit() else ""


def extract_from_shard_plan(
    cfg: Config,
    *,
    max_seconds: int = 60,
    dry_run: bool = False,
    limit_shards: int | None = None,
) -> RunResult:
    """Download minimal greedy InsectSet459 Parquet shards one by one, extract selected species to FLAC, delete shard."""
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    plan_path = cfg.state_dir / "insectset_shard_plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"Shard plan not found: {plan_path}")
    plan_json = json.loads(plan_path.read_text(encoding="utf-8"))

    sp_df = pd.read_parquet(cfg.manifests_dir / "audio_species_table.parquet")
    aud_cfg = cfg.splits.get("audio", {})
    cap_for = {
        "known": int(aud_cfg.get("known", {}).get("cap", 80)),
        "val_unknown": int(aud_cfg.get("unknown_candidate", {}).get("cap", 50)),
        "test_unknown": int(aud_cfg.get("unknown_candidate", {}).get("cap", 50)),
        "aux": int(aud_cfg.get("aux", {}).get("cap", 10)),
    }
    sel_insects = sp_df[(sp_df["class"] == "Insecta") & (sp_df["role"].isin(cap_for.keys()))]
    targets: dict[str, int] = {}
    meta_by_name: dict[str, dict[str, Any]] = {}
    for _, r in sel_insects.iterrows():
        disp = str(r["scientific_name"])
        role = str(r["role"])
        targets[disp] = cap_for[role]
        meta_by_name[disp.lower()] = {
            "disp": disp,
            "species_key": str(r["species_key"]),
            "role": role,
            "split": "val" if role == "val_unknown" else ("test" if role == "test_unknown" else "train"),
            "order": str(r.get("order") or ""),
            "family": str(r.get("family") or ""),
            "genus": str(r.get("genus") or ""),
        }
        if "cassinii" in disp.lower():
            meta_by_name[disp.lower().replace("cassinii", "cassini")] = meta_by_name[disp.lower()]

    chosen_shards = _select_greedy_shards(plan_json, {k: v for k, v in targets.items() if k in plan_json.get("species_row_counts", {})})
    if limit_shards is not None:
        chosen_shards = chosen_shards[:limit_shards]
    total_gb = sum(int(s["bytes"]) for s in chosen_shards) / 1e9

    res = RunResult()
    if dry_run:
        print(f"[dry-run] insectset shards: {len(chosen_shards)} shards ({total_gb:.2f} GB), {len(targets)} target species")
        res.skipped = len(chosen_shards)
        return res

    repo = cfg.sources.get("insectset", {}).get("hf_repo", "academic-datasets/InsectSet459")
    token = cfg.env("HF_TOKEN") or None
    manifest = Manifest(cfg.manifests_dir / "insectset.parquet")
    log = JsonlLogger(cfg.logs_dir / "insectset.jsonl", cfg.secret_values())
    ver = extractor_version(cfg.repo_root)

    existing_obs_ids = _load_existing_audio_obs_ids(cfg)
    seen_sha: set[str] = set()
    kept_counts: dict[str, int] = {k: 0 for k in targets}
    dup_obs_count = 0
    dup_sha_count = 0
    tmp_dir = cfg.state_dir / "insectset_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_audio_dir = cfg.state_dir / "insectset_raw"
    raw_audio_dir.mkdir(parents=True, exist_ok=True)

    # Restore already-extracted counts so reruns resume cleanly
    for r in manifest.rows():
        if r["status"] in ("ok", "skipped") and r.get("scientific_name") in kept_counts:
            kept_counts[str(r["scientific_name"])] += 1
        if r.get("sha256"):
            seen_sha.add(str(r["sha256"]))

    for s_idx, s_info in enumerate(chosen_shards, 1):
        shard_name = s_info["shard"]
        if all(kept_counts[k] >= targets[k] for k in kept_counts if k in plan_json.get("species_row_counts", {})):
            break
        print(f"[{s_idx}/{len(chosen_shards)}] downloading {shard_name} ({int(s_info['bytes'])/1e6:.1f} MB)...", flush=True)
        local_shard = Path(
            hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=f"data/{shard_name}",
                local_dir=str(tmp_dir),
                token=token,
            )
        )
        try:
            pf = pq.ParquetFile(local_shard)
            rgs_to_read = [int(rg["rg"]) for rg in s_info.get("row_groups", [])] or list(range(pf.num_row_groups))
            for rg in rgs_to_read:
                tbl = pf.read_row_group(rg)
                cols = tbl.to_pydict()
                n_rows = tbl.num_rows
                for i in range(n_rows):
                    sp_raw = str(cols["species_name"][i] or "").replace("_", " ").strip()
                    info_sp = meta_by_name.get(sp_raw.lower())
                    if info_sp is None:
                        continue
                    disp = info_sp["disp"]
                    if kept_counts[disp] >= targets[disp]:
                        continue
                    obs_raw = str(cols["observation"][i] or "")
                    oid = _extract_obs_id(obs_raw)
                    if oid and oid in existing_obs_ids:
                        dup_obs_count += 1
                        continue
                    audio_obj = cols["audio"][i]
                    if not isinstance(audio_obj, dict) or not audio_obj.get("bytes"):
                        continue
                    fn_orig = str(cols["file_name"][i] or audio_obj.get("path") or f"{shard_name}_{rg}_{i}.wav")
                    stem = sanitize_ntfs_component(Path(fn_orig).stem)
                    sk = sanitize_ntfs_component(info_sp["species_key"] or sanitize_slug(disp))
                    dest = cfg.bronze_dir / "insectset" / "audio" / sk / f"{stem}.flac"

                    if dest.exists() and dest.stat().st_size > 0:
                        kept_counts[disp] += 1
                        res.record(info_sp["role"], "skipped")
                        continue

                    ext = Path(fn_orig).suffix.lower() or ".wav"
                    raw_tmp = raw_audio_dir / f"{stem}{ext}"
                    raw_bytes = bytes(audio_obj["bytes"])
                    raw_tmp.write_bytes(raw_bytes)
                    ok, trimmed, err = trim_to_flac(raw_tmp, dest, max_seconds=max_seconds)
                    raw_tmp.unlink(missing_ok=True)
                    if not ok:
                        log.warn("insectset", "decode_failed", item=stem, error=err)
                        res.record(info_sp["role"], "failed")
                        continue
                    digest = sha256_file(dest)
                    if digest in seen_sha:
                        dest.unlink(missing_ok=True)
                        dup_sha_count += 1
                        continue
                    seen_sha.add(digest)
                    if oid:
                        existing_obs_ids.add(oid)
                    ainfo = verify_audio(dest)
                    lic = normalize_licence(str(cols["license"][i] or "")) or "CC-BY-4.0"
                    contrib = str(cols["contributor"][i] or "recordist").strip()
                    bg = str(cols["background"][i] or "").strip()
                    subset = str(cols["subset"][i] or "").strip()
                    manifest.upsert(
                        {
                            "source": "insectset",
                            "item_id": stem,
                            "role": info_sp["role"],
                            "split": info_sp["split"],
                            "species_raw": sp_raw,
                            "species_key": sk,
                            "scientific_name": disp,
                            "url": f"hf://{repo}/data/{shard_name}",
                            "local_path": cfg.relative_to_data(dest),
                            "bytes": dest.stat().st_size,
                            "sha256": digest,
                            "content_type": "audio/flac",
                            "licence": lic,
                            "attribution": f"InsectSet459; {contrib}" + (f" ({obs_raw})" if obs_raw else ""),
                            "group_id": contrib or oid or stem,
                            "duration_s": ainfo.duration_s,
                            "sample_rate": ainfo.sample_rate,
                            "retrieved_at": utc_now_iso(),
                            "status": "ok",
                            "extractor_version": ver,
                            "extra": {
                                "obs_id": oid,
                                "background": bg,
                                "subset": subset,
                                "trimmed": trimmed,
                                "order": info_sp["order"],
                                "family": info_sp["family"],
                                "genus": info_sp["genus"],
                                "is_insect_chorus": True,
                            },
                        }
                    )
                    kept_counts[disp] += 1
                    res.record(info_sp["role"], "ok", dest.stat().st_size)
        finally:
            manifest.save()
            # Always delete the raw Parquet shard immediately after extracting matching rows!
            local_shard.unlink(missing_ok=True)
            print(f"  -> deleted {shard_name}; extracted={res.ok}, dup_obs={dup_obs_count}, dup_sha={dup_sha_count}", flush=True)

    # Also clean any cached blobs inside tmp_dir
    for leftover in tmp_dir.rglob("*.parquet"):
        leftover.unlink(missing_ok=True)

    report = {
        "completed_at": utc_now_iso(),
        "shards_processed": len(chosen_shards),
        "extracted_ok": res.ok,
        "skipped": res.skipped,
        "failed": res.failed,
        "duplicates_obs_id": dup_obs_count,
        "duplicates_sha256": dup_sha_count,
        "per_species_counts": dict(sorted(kept_counts.items())),
    }
    (cfg.state_dir / "insectset_dedup_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return res


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    plan_df = read_plan(cfg.manifests_dir / "plan_audio.parquet")
    if plan_df.empty:
        return []
    sub = plan_df[plan_df["source"] == "insectset"]
    items: list[Item] = []
    for _, r in sub.iterrows():
        sk = sanitize_ntfs_component(str(r["species_key"]))
        iid = sanitize_ntfs_component(str(r["item_id"]))
        items.append(
            Item(
                source="insectset",
                item_id=str(r["item_id"]),
                url=str(r["url"]),
                local_path=f"bronze/insectset/audio/{sk}/{iid}.flac",
                role=str(r["role"]),
                split=str(r["split"]),
                species_raw=str(r.get("species_raw") or ""),
                species_key=str(r["species_key"]),
                scientific_name=str(r.get("scientific_name") or ""),
                gbif_key=int(r["gbif_key"]) if pd.notna(r.get("gbif_key")) else None,
                licence=normalize_licence(str(r.get("licence") or "")) or "CC-BY-4.0",
                attribution=f"InsectSet459 ({r.get('group_id') or 'recordist'})",
                group_id=str(r.get("group_id") or r["item_id"]),
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    from huggingface_hub import hf_hub_download

    res = RunResult()
    selected = items[: opts.limit] if opts.limit is not None else items
    if opts.dry_run:
        print(f"[dry-run] insectset: {len(selected)} clips -> bronze/insectset/audio/")
        res.skipped = len(selected)
        return res

    repo = cfg.sources.get("insectset", {}).get("hf_repo", "academic-datasets/InsectSet459")
    token = cfg.env("HF_TOKEN") or None
    manifest = Manifest(cfg.manifests_dir / "insectset.parquet")
    log = JsonlLogger(cfg.logs_dir / "insectset.jsonl", cfg.secret_values())
    ver = extractor_version(cfg.repo_root)
    max_s = int(opts.max_seconds or 60)

    for it in selected:
        dest = cfg.resolve_path(it.local_path)
        if not opts.force and dest.exists() and dest.stat().st_size > 0:
            info = verify_audio(dest)
            if info.ok:
                manifest.upsert(
                    base_manifest_row(
                        cfg,
                        it,
                        ver,
                        status="skipped",
                        sha256=sha256_file(dest),
                        nbytes=dest.stat().st_size,
                        content_type="audio/flac",
                        duration_s=info.duration_s,
                        sample_rate=info.sample_rate,
                    )
                )
                res.record(it.role, "skipped")
                continue
        try:
            tmp_dir = cfg.state_dir / "insectset_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            local_raw = hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=it.url,
                local_dir=str(tmp_dir),
                token=token,
            )
            ok, trimmed, err = trim_to_flac(Path(local_raw), dest, max_seconds=max_s)
            if not ok:
                raise RuntimeError(err)
            info = verify_audio(dest)
            manifest.upsert(
                base_manifest_row(
                    cfg,
                    it,
                    ver,
                    status="ok",
                    sha256=sha256_file(dest),
                    nbytes=dest.stat().st_size,
                    content_type="audio/flac",
                    duration_s=info.duration_s,
                    sample_rate=info.sample_rate,
                    extra={"trimmed": trimmed},
                )
            )
            res.record(it.role, "ok", dest.stat().st_size)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            manifest.upsert(base_manifest_row(cfg, it, ver, status="failed", sha256="", nbytes=0, content_type="audio/flac", error=err))
            res.record(it.role, "failed")
            res.failures.append({"item_id": it.item_id, "error": err})
            log.error("insectset", "item_failed", path=it.url, error=err)

    manifest.save()
    return res

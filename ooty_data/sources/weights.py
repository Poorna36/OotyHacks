"""M1 — Model weights downloader and manifest recorder."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.sources.base import Item, RunOptions, RunResult


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    models_cfg = cfg.sources.get("models", {})
    items: list[Item] = []
    for mid, spec in models_cfg.items():
        if not isinstance(spec, dict):
            continue
        repo = str(spec.get("repo") or spec.get("via") or "")
        items.append(
            Item(
                source="model",
                item_id=mid,
                url=repo,
                local_path=str(cfg.models_dir / mid),
                role="model",
                split="none",
                licence="per-model card",
                attribution=repo,
                extra=dict(spec),
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    from huggingface_hub import HfApi, snapshot_download

    os.environ["HF_HOME"] = str(cfg.models_dir / "hf")
    os.environ["TORCH_HOME"] = str(cfg.models_dir / "torch")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    res = RunResult()
    selected = items[: opts.limit] if opts.limit is not None else items
    if opts.dry_run:
        print(f"[dry-run] weights: {len(selected)} models -> {cfg.models_dir}")
        for it in selected:
            print(f"  - {it.item_id}: {it.url}")
        res.skipped = len(selected)
        return res

    token = cfg.env("HF_TOKEN") or None
    api = HfApi(token=token)
    log = JsonlLogger(cfg.logs_dir / "weights.jsonl", cfg.secret_values())
    rows: list[dict[str, Any]] = []

    for it in selected:
        spec = it.extra
        repo = str(spec.get("repo") or "")
        via = str(spec.get("via") or "")
        repo_type = str(spec.get("repo_type") or "model")
        dest_dir = cfg.models_dir / it.item_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        rev = ""
        nbytes = 0
        status = "ok"
        err = ""
        try:
            if repo.startswith("http"):
                # Git reference only (e.g. SINR stretch)
                status = "skipped"
                rev = "git-url-only"
            elif repo:
                info = api.repo_info(repo, repo_type=repo_type)
                rev = str(getattr(info, "sha", "") or "")
                allow = [spec["file"]] if spec.get("file") else None
                snapshot_download(
                    repo_id=repo,
                    repo_type=repo_type,
                    revision=rev or None,
                    local_dir=str(dest_dir),
                    allow_patterns=allow,
                    token=token,
                )
                nbytes = sum(f.stat().st_size for f in dest_dir.rglob("*") if f.is_file())
            elif via:
                rev = f"via:{via}"
                status = "ok"
            res.record("model", status, nbytes)
        except Exception as e:
            status = "failed"
            err = f"{type(e).__name__}: {e}"
            res.record("model", "failed")
            log.error("weights", "model_failed", url=repo, error=err)

        rows.append(
            {
                "model_id": it.item_id,
                "source": repo or via,
                "revision": rev,
                "local_dir": str(dest_dir),
                "bytes": nbytes,
                "licence": it.licence,
                "status": status,
                "error": err,
                "retrieved_at": utc_now_iso(),
            }
        )

    out = cfg.manifests_dir / "models.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return res

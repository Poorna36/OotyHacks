"""E0 — Environment, credentials, disk, GPU, and reachability check."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from ooty_data.core.config import Config
from ooty_data.core.log import utc_now_iso
from ooty_data.sources._common import make_client

# RULES § 7.5 and backendDocs/03 § "GPU": the ML side is tuned to peak just under this. A card with
# less total memory than the budget will run out during live analysis, so say so at doctor time
# rather than mid-demo.
PEAK_VRAM_BUDGET_GB = 7.0


def run_doctor(cfg: Config, *, skip_network: bool = False) -> tuple[bool, Path, list[dict[str, Any]]]:
    cfg.ensure_dirs()
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "required": required, "detail": detail})

    # 1. Python version
    pv = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add("python", sys.version_info >= (3, 12), f"Python {pv}")

    # 2. ffmpeg system binary
    add("ffmpeg", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "missing")

    # 3. Core packages
    for pkg in ("requests", "pandas", "pyarrow", "soundfile", "PIL", "yaml", "dotenv", "huggingface_hub"):
        mod_map = {"PIL": "pillow", "yaml": "pyyaml", "dotenv": "python-dotenv"}
        dist = mod_map.get(pkg, pkg)
        try:
            v = importlib.metadata.version(dist)
            add(f"pkg:{dist}", True, v, required=True)
        except importlib.metadata.PackageNotFoundError:
            add(f"pkg:{dist}", False, "not installed", required=True)

    # 4. Env keys (presence ONLY — never print values!)
    add(
        "env:KAGGLE",
        (cfg.has_env("KAGGLE_USERNAME") and cfg.has_env("KAGGLE_KEY"))
        or cfg.has_env("KAGGLE_API_TOKEN")
        or (Path.home() / ".kaggle" / "kaggle.json").exists(),
        "present"
        if ((cfg.has_env("KAGGLE_USERNAME") and cfg.has_env("KAGGLE_KEY")) or cfg.has_env("KAGGLE_API_TOKEN"))
        else "missing",
    )
    add(
        "env:GBIF",
        cfg.has_env("GBIF_USER") and cfg.has_env("GBIF_PWD") and cfg.has_env("GBIF_EMAIL"),
        "present (login currently noted as rejected; fallback ready)" if cfg.has_env("GBIF_USER") else "missing",
        required=False,
    )
    add(
        "env:HF_TOKEN",
        cfg.has_env("HF_TOKEN"),
        "present" if cfg.has_env("HF_TOKEN") else "missing (public repos still work)",
        required=False,
    )
    add(
        "env:ADAPTION_API_KEY",
        cfg.has_env("ADAPTION_API_KEY"),
        "present" if cfg.has_env("ADAPTION_API_KEY") else "missing",
        required=False,
    )

    # 5. Disk space & write access
    usage = shutil.disk_usage(cfg.data_dir)
    free_gb = usage.free / (1024**3)
    add("disk_data", free_gb >= 20.0, f"{free_gb:.1f} GB free at {cfg.data_dir}")
    probe = cfg.state_dir / ".doctor_write_test"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        add("write_data_dir", True, str(cfg.data_dir))
    except Exception as e:
        add("write_data_dir", False, str(e))

    # 6. GPU / PyTorch check
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            add("gpu", True, f"{name} ({vram_gb:.1f} GB, torch {torch.__version__}, cuda {torch.version.cuda})")
            add(
                "gpu_vram_budget",
                vram_gb >= PEAK_VRAM_BUDGET_GB,
                f"{vram_gb:.1f} GB total vs the {PEAK_VRAM_BUDGET_GB:.0f} GB peak the ML side is tuned for"
                + (
                    ""
                    if vram_gb >= PEAK_VRAM_BUDGET_GB
                    else ": live analysis can run out of memory on this card. Lower the batch size,"
                    " keep to one model at a time, or demo on a larger GPU."
                ),
                required=False,
            )
        else:
            add("gpu", False, f"CUDA unavailable (torch {torch.__version__})", required=False)
    except ImportError:
        add("gpu", False, "torch not installed", required=False)

    # 7. Network reachability (unless --skip-network)
    if not skip_network:
        client = make_client(cfg)
        try:
            code, _ = client.get_json(
                "https://api.gbif.org/v1/species/match",
                step="doctor",
                params={"name": "Rusa unicolor", "kingdom": "Animalia"},
            )
            add("net:gbif_api", code == 200, f"HTTP {code}")
        except Exception as e:
            add("net:gbif_api", False, str(e), required=False)

        if cfg.has_env("HF_TOKEN"):
            try:
                from huggingface_hub import HfApi

                who = HfApi(token=cfg.env("HF_TOKEN")).whoami()
                add("auth:hf", True, f"whoami ok (type={who.get('type', 'user')})", required=False)
            except Exception as e:
                add("auth:hf", False, str(e)[:120], required=False)

        try:
            resp = client.request(
                "HEAD",
                "https://huggingface.co/datasets/risashinoda/animalclap-dataset/resolve/main/all_metadata.csv",
                step="doctor",
            )
            code = resp.status_code
            resp.close()
            add("net:animalclap_meta", code in (200, 302, 307), f"HTTP {code}", required=False)
        except Exception as e:
            add("net:animalclap_meta", False, str(e)[:120], required=False)

    out_path = cfg.logs_dir / "doctor.json"
    out_path.write_text(
        json.dumps({"checked_at": utc_now_iso(), "checks": checks}, indent=2) + "\n",
        encoding="utf-8",
    )
    all_req_ok = all(c["ok"] for c in checks if c["required"])
    return all_req_ok, out_path, checks

"""T17 — Export models, thresholds, and models/registry.json."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import yaml

from ooty_ml.config import MLConfig


def run_t17_export(cfg: MLConfig, *, stage_b_kept: list[str] | None = None) -> dict[str, Any]:
    """Write models/registry.json with frozen split hash, seed, encoders, thresholds, calib, and val metrics."""
    sh_state = json.loads((cfg.data_cfg.state_dir / "split_hash.json").read_text(encoding="utf-8"))
    models_pq = cfg.data_cfg.manifests_dir / "models.parquet"
    encoders_info: dict[str, Any] = {}
    if models_pq.exists():
        mdf = pd.read_parquet(models_pq)
        for _, r in mdf.iterrows():
            encoders_info[str(r["model_id"])] = {
                "source": str(r["source"]),
                "revision": str(r["revision"]),
                "status": str(r["status"]),
            }

    def _read_json(p_name: str) -> dict[str, Any]:
        p = cfg.val_reports_dir / p_name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    thresh_p = cfg.ml_models_dir / "openset" / "thresholds.yaml"
    thresholds = yaml.safe_load(thresh_p.read_text(encoding="utf-8")) if thresh_p.exists() else {}

    calib = {
        "audio": json.loads((cfg.ml_models_dir / "calib" / "audio.json").read_text()) if (cfg.ml_models_dir / "calib" / "audio.json").exists() else {},
        "image": json.loads((cfg.ml_models_dir / "calib" / "image.json").read_text()) if (cfg.ml_models_dir / "calib" / "image.json").exists() else {},
    }
    conformal = json.loads((cfg.ml_models_dir / "conformal" / "qhat.json").read_text()) if (cfg.ml_models_dir / "conformal" / "qhat.json").exists() else {}
    fusion = json.loads((cfg.ml_models_dir / "fusion" / "fusion_params.json").read_text()) if (cfg.ml_models_dir / "fusion" / "fusion_params.json").exists() else {}

    registry = {
        "split_hash": sh_state["split_hash"],
        "seed": cfg.seed,
        "frozen_at": sh_state["frozen_at"],
        "encoders": encoders_info,
        "stage_b_kept": stage_b_kept or [],
        "thresholds": thresholds,
        "calibration": calib,
        "conformal": conformal,
        "fusion": fusion,
        "artifacts": {
            "heads_dir": str(cfg.ml_models_dir / "heads"),
            "calib_dir": str(cfg.ml_models_dir / "calib"),
            "openset_dir": str(cfg.ml_models_dir / "openset"),
            "conformal_dir": str(cfg.ml_models_dir / "conformal"),
            "fusion_dir": str(cfg.ml_models_dir / "fusion"),
            "taxonomy_dir": str(cfg.ml_models_dir / "taxonomy"),
            "discovery_dir": str(cfg.ml_models_dir / "discovery"),
            "noise_gate_dir": str(cfg.ml_models_dir / "noise_gate"),
            "emb_explorer_images": str(cfg.gold_results_dir / "emb_explorer_images.parquet"),
            "emb_explorer_audio": str(cfg.gold_results_dir / "emb_explorer_audio.parquet"),
        },
        "validation_metrics": {
            "t4_audio_heads": _read_json("t4_audio_heads.json"),
            "t5_image_heads": _read_json("t5_image_heads.json"),
            "t6_noise_gate": _read_json("t6_noise_gate.json"),
            "t7_calibration": _read_json("t7_calibration.json"),
            "t8_self_training": _read_json("t8_self_training.json"),
            "t9_openset": _read_json("t9_openset.json"),
            "t10_conformal": _read_json("t10_conformal.json"),
            "t11_fusion": _read_json("t11_fusion.json"),
            "t12_taxonomy": _read_json("t12_taxonomy.json"),
            "t13_discovery": _read_json("t13_discovery.json"),
            "t14_discovery_loop": _read_json("t14_discovery_loop.json"),
        },
    }

    reg_path = cfg.pretrained_dir / "registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return {"registry_path": str(reg_path), "split_hash": sh_state["split_hash"]}

"""Configuration and path helpers for ooty_ml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ooty_data.core.config import Config, load_config


@dataclass(frozen=True)
class MLConfig:
    data_cfg: Config
    reports_dir: Path
    val_reports_dir: Path
    emb_dir: Path
    quality_dir: Path
    gold_labels_dir: Path
    gold_results_dir: Path
    ml_models_dir: Path

    @property
    def seed(self) -> int:
        return self.data_cfg.seed

    @property
    def silver_dir(self) -> Path:
        return self.data_cfg.silver_dir

    @property
    def gold_dir(self) -> Path:
        return self.data_cfg.gold_dir

    @property
    def pretrained_dir(self) -> Path:
        return self.data_cfg.models_dir


def load_ml_config(root: Path | None = None) -> MLConfig:
    cfg = load_config(root)
    reports = cfg.repo_root / "reports"
    val_reports = reports / "val"
    ml_models = cfg.models_dir / "ooty_ml"
    emb = cfg.gold_dir / "emb"
    qual = cfg.gold_dir / "quality"
    glab = cfg.gold_dir / "labels"
    gres = cfg.gold_dir / "results"
    for d in (reports, val_reports, ml_models, emb, qual, glab, gres):
        d.mkdir(parents=True, exist_ok=True)
    return MLConfig(
        data_cfg=cfg,
        reports_dir=reports,
        val_reports_dir=val_reports,
        emb_dir=emb,
        quality_dir=qual,
        gold_labels_dir=glab,
        gold_results_dir=gres,
        ml_models_dir=ml_models,
    )

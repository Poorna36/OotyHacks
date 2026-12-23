"""Configuration, environment loading, and path helpers."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

SECRET_ENV_KEYS = (
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "GBIF_USER",
    "GBIF_PWD",
    "GBIF_EMAIL",
    "ADAPTION_API_KEY",
    "HF_TOKEN",
    "XC_API_KEY",
)

_NTFS_BAD_CHARS = re.compile(r'[:?*"<>|]')

REQUIRED_ENV_BY_STEP: dict[str, tuple[str, ...]] = {
    "birdclef": ("KAGGLE_USERNAME", "KAGGLE_KEY"),
    "gbif_submit": ("GBIF_USER", "GBIF_PWD", "GBIF_EMAIL"),
    "adaption": ("ADAPTION_API_KEY",),
}


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing RULES.md or config/."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "RULES.md").exists() or (candidate / "config").is_dir():
            return candidate
    return cur


def sanitize_ntfs_component(name: str) -> str:
    """Replace characters disallowed on NTFS filesystems."""
    cleaned = _NTFS_BAD_CHARS.sub("_", name)
    cleaned = cleaned.strip().rstrip(".")
    return cleaned or "unnamed"


def sanitize_slug(text: str) -> str:
    """Create an ASCII/NTFS-safe slug from a scientific or arbitrary name."""
    s = text.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    return s or "unknown"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Config:
    repo_root: Path
    data_dir: Path
    models_dir: Path
    sources: dict[str, Any]
    splits: dict[str, Any]
    seed: int = 2026
    workers: int = 8
    user_agent: str = "ooty-hacks-research/0.1"
    config_sha256: str = ""
    _secret_values: tuple[str, ...] = field(default_factory=tuple, repr=False)

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "manifests" / "runs"

    @property
    def review_dir(self) -> Path:
        return self.data_dir / "review"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.models_dir,
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.manifests_dir,
            self.runs_dir,
            self.review_dir,
            self.logs_dir,
            self.state_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        for src in (
            "animalclap/meta",
            "animalclap/audio",
            "insectset/meta",
            "insectset/audio",
            "birdclef/meta",
            "birdclef/audio",
            "birdclef/soundscapes",
            "gbif_sound",
            "esc50",
            "wcs/meta",
            "wcs/images",
            "swg/meta",
            "swg/images",
            "small_animals",
            "inat",
            "gbif",
            "iucn",
            "dem",
            "smartwilds/meta",
            "smartwilds/audio",
            "smartwilds/camera",
            "adaption",
            "organiser",
            "names/match",
        ):
            (self.bronze_dir / src).mkdir(parents=True, exist_ok=True)

    def relative_to_data(self, path: Path) -> str:
        """Store manifest local_path relative to data_dir (or repo_root if outside)."""
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.data_dir.resolve()).as_posix()
        except ValueError:
            try:
                return resolved.relative_to(self.repo_root.resolve()).as_posix()
            except ValueError:
                return resolved.as_posix()

    def resolve_path(self, local_path: str) -> Path:
        p = Path(local_path)
        if p.is_absolute():
            return p
        cand = self.data_dir / p
        if cand.exists():
            return cand
        cand_repo = self.repo_root / p
        if cand_repo.exists():
            return cand_repo
        return cand

    def has_env(self, key: str) -> bool:
        val = os.environ.get(key, "")
        return bool(val and val.strip())

    def env(self, key: str, default: str = "") -> str:
        return os.environ.get(key, default).strip()

    def secret_values(self) -> tuple[str, ...]:
        return self._secret_values

    def validate_for_step(self, step: str) -> list[str]:
        missing: list[str] = []
        if step == "birdclef":
            has_pair = self.has_env("KAGGLE_USERNAME") and self.has_env("KAGGLE_KEY")
            has_tok = self.has_env("KAGGLE_API_TOKEN")
            has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
            if not (has_pair or has_tok or has_file):
                missing.append("KAGGLE_USERNAME+KAGGLE_KEY (or ~/.kaggle/kaggle.json)")
            return missing
        for key in REQUIRED_ENV_BY_STEP.get(step, ()):
            if not self.has_env(key):
                missing.append(key)
        return missing


def compute_config_hash(sources_path: Path, splits_path: Path) -> str:
    h = hashlib.sha256()
    for p in (sources_path, splits_path):
        if p.exists():
            h.update(p.name.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def load_config(
    repo_root: Path | None = None,
    *,
    load_dotenv_file: bool = True,
) -> Config:
    root = find_repo_root(repo_root)
    if load_dotenv_file:
        env_file = root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)

    sources_path = root / "config" / "sources.yaml"
    splits_path = root / "config" / "splits.yaml"
    sources = _load_yaml(sources_path)
    splits = _load_yaml(splits_path)

    raw_data = os.environ.get("OOTY_DATA_DIR", "./data").strip() or "./data"
    data_dir = Path(raw_data)
    if not data_dir.is_absolute():
        data_dir = (root / data_dir).resolve()

    raw_models = os.environ.get("OOTY_MODELS_DIR", "./models").strip() or "./models"
    models_dir = Path(raw_models)
    if not models_dir.is_absolute():
        models_dir = (root / models_dir).resolve()

    seed_str = os.environ.get("OOTY_SEED", str(splits.get("seed", 2026))).strip()
    seed = int(seed_str) if seed_str.isdigit() else 2026

    workers_str = os.environ.get("OOTY_WORKERS", "8").strip()
    workers = int(workers_str) if workers_str.isdigit() else 8

    ua = os.environ.get("OOTY_USER_AGENT", "ooty-hacks-research/0.1").strip() or "ooty-hacks-research/0.1"

    secrets: list[str] = []
    for k in SECRET_ENV_KEYS:
        v = os.environ.get(k, "")
        if v and len(v.strip()) >= 4:
            secrets.append(v.strip())

    return Config(
        repo_root=root,
        data_dir=data_dir,
        models_dir=models_dir,
        sources=sources,
        splits=splits,
        seed=seed,
        workers=workers,
        user_agent=ua,
        config_sha256=compute_config_hash(sources_path, splits_path),
        _secret_values=tuple(sorted(set(secrets), key=len, reverse=True)),
    )

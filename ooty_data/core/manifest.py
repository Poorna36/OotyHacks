"""Parquet manifest management with schema enforcement and upsert."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ooty_data.core.log import utc_now_iso

VALID_ROLES = {
    "known",
    "val_unknown",
    "test_unknown",
    "aux",
    "probe",
    "noise",
    "soundscape_train",
    "soundscape_demo",
    "registry",
    "reference",
    "validation",
    "organiser",
    "model",
    "discovery_demo",
    "herp_trap_test",
    "outlier_exposure",
}

VALID_SPLITS = {"train", "val", "test", "none"}
VALID_STATUSES = {"ok", "failed", "skipped", "quarantined"}

MANIFEST_SCHEMA = pa.schema(
    [
        ("source", pa.string()),
        ("item_id", pa.string()),
        ("role", pa.string()),
        ("split", pa.string()),
        ("species_raw", pa.string()),
        ("species_key", pa.string()),
        ("scientific_name", pa.string()),
        ("common_name", pa.string()),
        ("kingdom", pa.string()),
        ("phylum", pa.string()),
        ("class", pa.string()),
        ("order", pa.string()),
        ("family", pa.string()),
        ("genus", pa.string()),
        ("species", pa.string()),
        ("gbif_key", pa.int64()),
        ("gbif_accepted_key", pa.int64()),
        ("resolution_status", pa.string()),
        ("source_dataset", pa.string()),
        ("source_id", pa.string()),
        ("publisher", pa.string()),
        ("basisOfRecord", pa.string()),
        ("url", pa.string()),
        ("local_path", pa.string()),
        ("bytes", pa.int64()),
        ("sha256", pa.string()),
        ("content_type", pa.string()),
        ("licence", pa.string()),
        ("attribution", pa.string()),
        ("recorded_at", pa.string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("elevation_m", pa.float64()),
        ("location_id", pa.string()),
        ("group_id", pa.string()),
        ("duration_s", pa.float64()),
        ("sample_rate", pa.int64()),
        ("width", pa.int64()),
        ("height", pa.int64()),
        ("retrieved_at", pa.string()),
        ("status", pa.string()),
        ("error", pa.string()),
        ("extractor_version", pa.string()),
        ("extra_json", pa.string()),
    ]
)

TAXONOMY_SORT_COLS = ("class", "order", "family", "genus", "species")

REQUIRED_COLUMNS = (
    "source",
    "item_id",
    "role",
    "split",
    "url",
    "local_path",
    "bytes",
    "sha256",
    "content_type",
    "licence",
    "attribution",
    "retrieved_at",
    "status",
    "extractor_version",
)

MANIFEST_COLUMNS = [f.name for f in MANIFEST_SCHEMA]


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one manifest row dictionary."""
    out: dict[str, Any] = {col: None for col in MANIFEST_COLUMNS}
    for k, v in row.items():
        if k == "extra" and isinstance(v, dict):
            out["extra_json"] = json.dumps(v, ensure_ascii=False, default=str)
        elif k in out:
            out[k] = v

    if out["retrieved_at"] is None:
        out["retrieved_at"] = utc_now_iso()
    if out["extra_json"] is None:
        out["extra_json"] = "{}"
    if out["bytes"] is None:
        out["bytes"] = 0

    for col in REQUIRED_COLUMNS:
        if out[col] is None:
            raise ValueError(f"Manifest row missing required column '{col}': {row.get('source')}/{row.get('item_id')}")
    if out["role"] not in VALID_ROLES:
        raise ValueError(f"Invalid manifest role '{out['role']}' for {out['source']}/{out['item_id']}")
    if out["split"] not in VALID_SPLITS:
        raise ValueError(f"Invalid manifest split '{out['split']}' for {out['source']}/{out['item_id']}")
    if out["status"] not in VALID_STATUSES:
        raise ValueError(f"Invalid manifest status '{out['status']}' for {out['source']}/{out['item_id']}")

    for int_col in ("gbif_key", "gbif_accepted_key", "bytes", "sample_rate", "width", "height"):
        val = out[int_col]
        if val is not None:
            out[int_col] = int(val)
    if out["gbif_accepted_key"] is None and out["gbif_key"] is not None:
        out["gbif_accepted_key"] = out["gbif_key"]
    if out["source_dataset"] is None:
        out["source_dataset"] = out["source"]
    if out["source_id"] is None:
        out["source_id"] = out["item_id"]
    for flt_col in ("lat", "lon", "elevation_m", "duration_s"):
        val = out[flt_col]
        if val is not None:
            out[flt_col] = float(val)
    for str_col in (
        "source",
        "item_id",
        "role",
        "split",
        "species_raw",
        "species_key",
        "scientific_name",
        "common_name",
        "kingdom",
        "phylum",
        "class",
        "order",
        "family",
        "genus",
        "species",
        "resolution_status",
        "source_dataset",
        "source_id",
        "publisher",
        "basisOfRecord",
        "url",
        "local_path",
        "sha256",
        "content_type",
        "licence",
        "attribution",
        "recorded_at",
        "location_id",
        "group_id",
        "retrieved_at",
        "status",
        "error",
        "extractor_version",
        "extra_json",
    ):
        if out[str_col] is not None:
            out[str_col] = str(out[str_col])
    return out


class Manifest:
    """Thread-safe parquet manifest with upsert by (source, item_id)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        table = pq.read_table(self.path)
        records = table.to_pylist()
        for rec in records:
            key = (str(rec["source"]), str(rec["item_id"]))
            self._rows[key] = {col: rec.get(col) for col in MANIFEST_COLUMNS}

    def get(self, source: str, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((str(source), str(item_id)))
            return dict(row) if row is not None else None

    def upsert(self, row: dict[str, Any]) -> None:
        norm = normalize_row(row)
        key = (norm["source"], norm["item_id"])
        with self._lock:
            self._rows[key] = norm

    def upsert_many(self, rows: list[dict[str, Any]]) -> None:
        norms = [normalize_row(r) for r in rows]
        with self._lock:
            for n in norms:
                self._rows[(n["source"], n["item_id"])] = n

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(self._rows[k]) for k in sorted(self._rows.keys())]

    def to_dataframe(self) -> pd.DataFrame:
        data = self.rows()
        if not data:
            return pd.DataFrame(columns=MANIFEST_COLUMNS)
        return pd.DataFrame(data, columns=MANIFEST_COLUMNS)

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            sorted_keys = sorted(self._rows.keys())
            cols: dict[str, list[Any]] = {col: [] for col in MANIFEST_COLUMNS}
            for k in sorted_keys:
                r = self._rows[k]
                for col in MANIFEST_COLUMNS:
                    cols[col].append(r.get(col))
            table = pa.table(cols, schema=MANIFEST_SCHEMA)
            tmp = self.path.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp, compression="snappy")
            tmp.replace(self.path)

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)


def read_all_manifests(manifests_dir: Path, *, exclude_prefixes: tuple[str, ...] = ("plan_",)) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if not manifests_dir.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    for p in sorted(manifests_dir.glob("*.parquet")):
        if any(p.name.startswith(pref) for pref in exclude_prefixes):
            continue
        if p.name == "models.parquet":
            continue
        df = pd.read_parquet(p)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def write_plan(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_plan(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)

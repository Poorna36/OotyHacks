"""Offline unit tests for ooty_data.core.manifest."""

from __future__ import annotations

from pathlib import Path

import pytest

from ooty_data.core.manifest import MANIFEST_COLUMNS, Manifest


def _valid_row(item_id: str = "x1", status: str = "ok") -> dict:
    return {
        "source": "animalclap",
        "item_id": item_id,
        "role": "known",
        "split": "train",
        "url": "https://example.com/a.flac",
        "local_path": "bronze/animalclap/a.flac",
        "bytes": 123,
        "sha256": "abc",
        "content_type": "audio/flac",
        "licence": "CC-BY-4.0",
        "attribution": "tester",
        "status": status,
        "extractor_version": "0.1.0+test",
    }


def test_upsert_no_duplicates_and_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "m.parquet"
    m = Manifest(p)
    m.upsert(_valid_row("a", "failed"))
    m.upsert(_valid_row("a", "ok"))
    m.upsert(_valid_row("b", "ok"))
    m.save()
    assert len(m) == 2

    m2 = Manifest(p)
    assert len(m2) == 2
    assert m2.get("animalclap", "a")["status"] == "ok"
    df = m2.to_dataframe()
    assert list(df.columns) == MANIFEST_COLUMNS


def test_missing_required_raises(tmp_path: Path) -> None:
    m = Manifest(tmp_path / "m.parquet")
    bad = _valid_row("a")
    del bad["licence"]
    with pytest.raises(ValueError, match="licence"):
        m.upsert(bad)

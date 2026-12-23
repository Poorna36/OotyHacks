"""Shared source module contract dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    source: str
    item_id: str
    url: str
    local_path: str
    role: str
    split: str = "none"
    species_raw: str = ""
    species_key: str = ""
    scientific_name: str = ""
    gbif_key: int | None = None
    licence: str = ""
    attribution: str = ""
    recorded_at: str | None = None
    lat: float | None = None
    lon: float | None = None
    elevation_m: float | None = None
    location_id: str | None = None
    group_id: str | None = None
    expected_bytes: int | None = None
    expected_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOptions:
    limit: int | None = None
    dry_run: bool = False
    workers: int | None = None
    retry_failed: bool = False
    force: bool = False
    max_seconds: int = 60


@dataclass
class RunResult:
    ok: int = 0
    skipped: int = 0
    failed: int = 0
    quarantined: int = 0
    bytes_downloaded: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    by_role: dict[str, dict[str, int]] = field(default_factory=dict)

    def record(self, role: str, status: str, nbytes: int = 0) -> None:
        if status == "ok":
            self.ok += 1
            self.bytes_downloaded += nbytes
        elif status == "skipped":
            self.skipped += 1
        elif status == "quarantined":
            self.quarantined += 1
        else:
            self.failed += 1
        bucket = self.by_role.setdefault(role, {"ok": 0, "skipped": 0, "failed": 0, "quarantined": 0})
        if status in bucket:
            bucket[status] += 1

    def to_counts(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "skipped": self.skipped,
            "failed": self.failed,
            "quarantined": self.quarantined,
            "by_role": self.by_role,
        }

    def exit_code(self) -> int:
        if self.failed > 0 and (self.ok > 0 or self.skipped > 0):
            return 3
        if self.failed > 0:
            return 1
        return 0

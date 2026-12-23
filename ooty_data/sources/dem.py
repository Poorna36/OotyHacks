"""D7 — Copernicus DEM elevation lookup via Open-Meteo."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.sources._common import make_client
from ooty_data.sources.base import Item, RunOptions, RunResult


def collect_coordinates(cfg: Config, *, round_decimals: int = 3) -> list[tuple[float, float]]:
    coords: set[tuple[float, float]] = {(round(11.41, round_decimals), round(76.70, round_decimals))}  # Ooty sanity point
    # From GBIF fallback or download
    fb = cfg.bronze_dir / "gbif" / "fallback" / "occurrences.parquet"
    if fb.exists():
        df = pd.read_parquet(fb, columns=["decimalLatitude", "decimalLongitude"]).dropna()
        for lat, lon in zip(df["decimalLatitude"], df["decimalLongitude"]):
            try:
                coords.add((round(float(lat), round_decimals), round(float(lon), round_decimals)))
            except (TypeError, ValueError):
                continue
    return sorted(coords)


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    dec = int(cfg.sources.get("dem", {}).get("round_decimals", 3))
    pts = collect_coordinates(cfg, round_decimals=dec)
    return [
        Item(
            source="dem",
            item_id=f"{lat:.3f}_{lon:.3f}",
            url=cfg.sources.get("dem", {}).get("endpoint", "https://api.open-meteo.com/v1/elevation"),
            local_path="bronze/dem/elevation.parquet",
            role="reference",
            split="none",
            lat=lat,
            lon=lon,
            licence="free non-commercial (attribute Copernicus DEM GLO-90)",
            attribution="Copernicus DEM GLO-90 via Open-Meteo",
        )
        for lat, lon in pts
    ]


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    res = RunResult()
    selected = items[: opts.limit] if opts.limit is not None else items
    if opts.dry_run:
        print(f"[dry-run] dem: {len(selected)} unique coordinates -> bronze/dem/elevation.parquet")
        res.skipped = len(selected)
        return res

    dem_cfg = cfg.sources.get("dem", {})
    endpoint = str(dem_cfg.get("endpoint", "https://api.open-meteo.com/v1/elevation"))
    batch_size = int(dem_cfg.get("batch", 100))
    out_path = cfg.bronze_dir / "dem" / "elevation.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = cfg.bronze_dir / "dem" / "cache.json"
    cache: dict[str, float] = {}
    if cache_path.exists() and not opts.force:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    todo = [(it.lat, it.lon) for it in selected if it.lat is not None and it.lon is not None and f"{it.lat:.3f}_{it.lon:.3f}" not in cache]
    log = JsonlLogger(cfg.logs_dir / "dem.jsonl", cfg.secret_values())
    client = make_client(cfg, log)

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        lats = ",".join(f"{lat:.3f}" for lat, _ in chunk)
        lons = ",".join(f"{lon:.3f}" for _, lon in chunk)
        code, data = client.get_json(endpoint, step="dem", params={"latitude": lats, "longitude": lons})
        if code == 200 and isinstance(data, dict) and isinstance(data.get("elevation"), list):
            for (lat, lon), elev in zip(chunk, data["elevation"]):
                cache[f"{lat:.3f}_{lon:.3f}"] = float(elev)
                res.record("reference", "ok")
        else:
            for lat, lon in chunk:
                res.record("reference", "failed")
            log.warn("dem", "batch_failed", offset=i, status=code)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    now = utc_now_iso()
    rows: list[dict[str, Any]] = []
    for k, elev in sorted(cache.items()):
        lat_s, lon_s = k.split("_", 1)
        rows.append(
            {
                "lat_r": float(lat_s),
                "lon_r": float(lon_s),
                "elevation_m": float(elev),
                "source": "copernicus-dem-glo90",
                "retrieved_at": now,
            }
        )
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    return res

# D7 — Elevation (Open-Meteo, Copernicus DEM)

| Owner | Step | Size | Licence | Key needed |
|---|---|---|---|---|
| A | E8 | MB | Free API (non-commercial); attribute Copernicus DEM GLO-90 | None |

## Why we use it
Elevation drives the ecology prior ("this species at 2,300 m?") and the elevation trends, but only 1,989 of 748,666 GBIF rows carry one. Open-Meteo returns the Copernicus 90 m DEM height for any coordinate.

## Method
1. Collect coordinates from the GBIF table (and iNat / AnimalCLAP / BirdCLEF metadata, plus organiser data later); round to **0.001°** (≈ 110 m) and de-duplicate.
2. Call in batches of 100:
```
GET https://api.open-meteo.com/v1/elevation?latitude=11.410,11.402,…&longitude=76.700,76.695,…
→ {"elevation":[2236.0, 2210.0, …]}
```
3. ≈ 1 request/s, cache every response, resume from the last batch; stay under the daily call limit (10,000 calls/day at the time of writing).
4. Output `data/bronze/dem/elevation.parquet`: `lat_r, lon_r, elevation_m, source="copernicus-dem-glo90", retrieved_at`.

## Checks
Elevation for 100% of unique coordinates · Ooty (11.41, 76.70) ≈ 2,236 m (±100 m) · values within 0–2,640 m for the box (Doddabetta, the highest point, is 2,637 m; anything above is logged and capped).

## Fallback
If the API is down: download the Copernicus GLO-90 tile(s) covering the box once and sample them locally with `rasterio` (verify tile names).

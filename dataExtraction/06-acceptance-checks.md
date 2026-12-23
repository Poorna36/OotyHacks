# 06 — Acceptance checks (`python -m ooty_data checks`)

Runs every check, writes `data/review/checks.md`, and exits non-zero if any **FAIL**. Then `python -m ooty_data health` turns the results into `data/gold/app/data_health.json`, which the dashboard's Data health page shows (schema: `DataHealth` in `../frontendDocs/04-data-contract.md`).

| # | Check | How it is computed | Pass rule |
|---|---|---|---|
| 1 | Counts | Manifest `status = ok` per source and role vs the plan | ≥ 95% of each role; every failure listed with its error |
| 2 | Audio decodes | `soundfile.info` on every audio file | 100% open; BirdCLEF sample rate 32 kHz; AnimalCLAP/InsectSet clips decode (any rate) and are ≤ 60 s after trimming; no bats in the audio targets; duration > 0 |
| 3 | Images decode | Pillow `verify()` + reopen | 100% open; width and height > 0 |
| 4 | Licences | Manifest `licence` and `attribution` non-empty | 100% |
| 5 | Species roles | Each `species_key` appears in exactly one role | 0 violations |
| 6 | Genus-disjoint auxiliaries | Genera of `aux` ∩ genera of `val_unknown ∪ test_unknown` | Empty set |
| 7 | Grouped splits | Audio: an `author` never in two splits of one species; images: a `location_id` never in both train and test | 0 violations |
| 8 | Exact duplicates | Same `sha256` in two splits | 0 (near-duplicates are checked in silver) |
| 9 | GBIF | Rows in the download vs 748,666 (checked live); DOI present | Within ±5%; DOI recorded |
| 10 | IUCN | Matched species with a category (DD/NE allowed) | ≥ 90% |
| 11 | DEM | Unique coordinates with an elevation; sanity: Ooty (11.41, 76.70) ≈ 2,236 m | 100%; Ooty within ±100 m (90 m DEM) |
| 12 | SmartWilds | Chosen 24 h window: audio coverage and camera triggers per hour | Continuous audio; triggers in ≥ 12 of 24 hours |
| 13 | Names | Flagged names with an empty `decision` | 0 |
| 14 | Split hash | Run record `split_hash` equals the frozen value | Equal |
| 15 | Models | Every M1 file present, size matches, revision recorded | 100% |

Each data-health source card in the dashboard gets: files/rows, missing %, duplicates removed, name flags, label issues (filled in silver), quarantined rows, licence and a status (`good` all pass · `warning` a WARN · `serious` a FAIL with fallback in use · `critical` a FAIL without fallback).

# 05 — Layout, manifests, logs and rules every extractor follows

## 1. Folder layout
```
data/
  bronze/<source>/            raw files exactly as downloaded (read-only after write)
    animalclap/meta/  animalclap/audio/<species_key>/<recording_id>.flac      (frogs, mammals, insects; trimmed ≤ 60 s)
    insectset/meta/   insectset/audio/<species_key>/<file>
    birdclef/meta/  birdclef/audio/<primary_label>/<file>.ogg  birdclef/soundscapes/<file>.ogg   (auxiliary birds + soundscapes)
    swg/meta/  swg/images/…   small_animals/<ca|oh|in>/meta/  small_animals/<ca|oh|in>/images/…
    esc50/repo/  esc50/regroup.csv
    gbif/<download_key>/<download_key>.csv  gbif/<download_key>/download.json   (SIMPLE_CSV: one tab-separated file)
    wcs/meta/  wcs/images/<file_name as in the JSON>
    inat/<species_key>/<gbifID>_<n>.jpg
    iucn/<accepted_key>.json
    dem/elevation.parquet
    smartwilds/audio/  smartwilds/camera/
    adaption/
    organiser/<YYYYMMDD-HHMM>/
    names/match/<slug>.json
  silver/<source>/            cleaned + normalised (Parquet tables, resampled audio, resized images)
  gold/                       splits, embeddings, features, app exports (gold/app/ = what the API serves)
  manifests/<source>.parquet  one row per file (schema below)
  manifests/plan_*.parquet    what E1b decided to download
  manifests/runs/<step>-<UTC timestamp>.json   run records
  review/                     name_flags.csv, splits.md, checks.md
  logs/<step>.jsonl           one JSON object per event
  state/                      .part downloads, <step>.retry.jsonl, gbif_download.json
models/<model_id>/            weight caches (HF cache dirs pointed here)
```
File names keep the source's own IDs (XC number, WCS `file_name`, GBIF `gbifID`) so every file traces back to its origin.

## 2. Manifest schema (`data/manifests/<source>.parquet`)
| Column | Type | Required | Meaning |
|---|---|---|---|
| `source` | str | ✓ | `animalclap`, `insectset`, `birdclef`, `esc50`, `gbif`, `wcs`, `swg`, `small_animals`, `inat`, `iucn`, `dem`, `smartwilds`, `adaption`, `organiser`, `model` |
| `item_id` | str | ✓ | Stable ID within the source (e.g. `XC134896`, WCS image id, `gbifID_1`) |
| `role` | str | ✓ | `known`, `val_unknown`, `test_unknown`, `aux`, `probe`, `noise`, `soundscape_train`, `soundscape_demo`, `registry`, `reference`, `validation`, `organiser`, `model` |
| `split` | str | ✓ | `train`, `val`, `test`, `none` |
| `species_raw` | str | | Name exactly as in the source |
| `species_key` | str | | Our key (slug of the GBIF accepted name; BirdCLEF code for auxiliary birds) |
| `scientific_name` | str | | Display scientific name |
| `gbif_key` | int | | Accepted GBIF key |
| `url` | str | ✓ | Where it came from |
| `local_path` | str | ✓ | Relative to repo root |
| `bytes` | int | ✓ | File size |
| `sha256` | str | ✓ | Content hash |
| `content_type` | str | ✓ | `audio/ogg`, `image/jpeg`, `text/csv`, … |
| `licence` | str | ✓ | e.g. `CC-BY-NC-4.0`, `CDLA-Permissive-1.0`, `competition` |
| `attribution` | str | ✓ | Author / rights holder / dataset citation |
| `recorded_at` | str | | ISO 8601 if known |
| `lat`, `lon`, `elevation_m` | float | | If known |
| `location_id` | str | | Camera location / site |
| `group_id` | str | | Grouping key for splits (`author` for audio, `location` for images) |
| `duration_s`, `sample_rate` | float, int | | Audio |
| `width`, `height` | int | | Images |
| `retrieved_at` | str | ✓ | UTC timestamp |
| `status` | str | ✓ | `ok`, `failed`, `skipped`, `quarantined` |
| `error` | str | | Last error if failed |
| `extractor_version` | str | ✓ | Package version + git commit |

Manifests are upserted by `(source, item_id)`; a rerun never duplicates rows.

## 3. Run record (`data/manifests/runs/<step>-<ts>.json`)
`step`, `started_at`, `ended_at`, `git_commit`, `config_sha256` (sources.yaml + splits.yaml), `split_hash` (after E1b), `seed`, `args`, `counts` (ok / failed / skipped per role), `bytes_downloaded`, `package_versions`, `notes`.

## 4. Logs (`data/logs/<step>.jsonl`)
One line per event: `{"ts", "step", "level", "event", "url"?, "path"?, "bytes"?, "ms"?, "status"?, "error"?}`. Secrets are redacted before writing (any value from `.env` is replaced with `***`).

## 5. Downloads: resume and verification
1. Target path is deterministic from the item ID.
2. If the target exists and its size (and hash, when the source publishes one) matches the manifest → skip (`status: skipped`).
3. Otherwise download to `data/state/<…>.part` with HTTP Range resume when the server supports it, then verify (size; decode check for audio/images) and atomically rename.
4. Failures append to `data/state/<step>.retry.jsonl`; `--retry-failed` processes only those.

## 6. Politeness (per host)
| Host | Max concurrent | Rate |
|---|---|---|
| Kaggle API | 6 | — |
| LILA bucket (storage.googleapis.com) | 16 | — |
| iNaturalist static photos | 4 | — |
| api.gbif.org | 3 | ≤ 3 requests/s |
| api.open-meteo.com | 1 | ≈ 1 request/s, 100 coordinates per request |
| Hugging Face | 4 | — |

Retry on 429, 5xx and timeouts with exponential backoff (1, 2, 4, 8, 16 s; max 5 tries), honouring `Retry-After`. User-Agent: `OOTY_USER_AGENT` (generic, no personal details).

## 7. Licences and publication
| Source | We may publish |
|---|---|
| BirdCLEF 2024 | Manifests and code only — never re-host audio |
| AnimalCLAP audio (iNat / Xeno-canto) | Manifests (URLs + attribution) only — mostly NC licences, never re-host |
| InsectSet459 | CC-BY / CC0: may be shared with credit, but we publish manifests only |
| SWG / Small Animals (LILA) | Frame IDs + URLs; credit as LILA asks |
| ESC-50 (CC BY-NC 3.0) | Manifests only; non-commercial use |
| WCS (CDLA-Permissive 1.0) | Frame IDs + URLs; credit WCS / LILA |
| iNaturalist via GBIF | URLs + per-photo licence and rights holder; never re-host NC photos |
| GBIF | Derived tables with the download DOI citation |
| IUCN via GBIF | Nothing redistributed; categories used internally |
| SmartWilds (CC0) | Anything, credited |
| Adaption corpora | Ours; labelled synthetic |

## 8. Secrets
Loaded from `.env` with `python-dotenv` at startup; never printed, logged or written to manifests; `kaggle.json` must be chmod 600 (doctor checks).

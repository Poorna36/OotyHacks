# 03 — Runbook: steps E0–E12

All commands run from `~/Projects/WORK/ooty` with the venv active. Every step accepts `--limit N` (smoke test), `--dry-run` (print what it would do), `--workers N`, `--retry-failed` and `--force` (see `08`). **Always run `--limit 2` first**, then the full step.

## Order and dependencies
```
E0 doctor ──┬─> E6a gbif submit (async) ───────────────┐
            ├─> E3 esc50                                 │
            ├─> E10 weights                              │
            ├─> E11a adaption estimate                   │
            └─> E1 metadata ─> E1b names + splits ─> [team sign-off] ─┬─> E2 animalclap + insectset audio (+ E2c birdclef aux/soundscapes)
                                                                       ├─> E4 wcs frames (+ E4b swg, small animals)
                                                                       ├─> E5 inat photos
                                                                       └─> E9 smartwilds
                                  E6b gbif fetch (when ready) ─> E7 iucn ─> E8 dem ─> E11b adaption adaptive-data
all of the above ─> checks ─> health (data_health.json) ─> E12 organiser data at 12:00
```

## Steps
| Step | Command | Does | Output | Owner | Time (est.) |
|---|---|---|---|---|---|
| E0 | `python -m ooty_data doctor` | Checks Python + packages, `.env` keys present, Kaggle auth (lists BirdCLEF files), AnimalCLAP metadata reachable, GBIF auth (lists own downloads), HF `whoami`, Adaption key present, disk ≥ 20 GB, GPU (if torch installed), write access; creates the folder layout | `data/logs/doctor.json` (✓/✗ per check) | All | 5–20 min |
| E6a | `python -m ooty_data gbif submit` | Submits the occurrence download request (predicate in `sources/D3`) | `data/state/gbif_download.json` (key, status) | A | 2 min |
| E1 | `python -m ooty_data metadata` | AnimalCLAP `all_metadata.csv` + `species_traits.csv`; InsectSet459 annotations; BirdCLEF `train_metadata.csv` (auxiliary birds + soundscapes); WCS, SWG and Small Animals COCO-CT JSON + `wcs_specieslist.csv`; LILA dataset index; ESC-50 `meta/esc50.csv`; SmartWilds file index (both repos) | `data/bronze/*/meta/` + manifests | A | 15–20 min |
| E1b | `python -m ooty_data names` → `python -m ooty_data splits` → review → `python -m ooty_data splits --freeze` | Name matching, flags, three-way splits, per-source download lists | `data/review/name_flags.csv`, `data/review/splits.md`, `data/manifests/plan_*.parquet`, split hash in the run record | A (+ team 10 min) | 20 + 10 min |
| E2 | `python -m ooty_data animalclap --workers 4` · `python -m ooty_data insectset` | Frog, mammal and insect clips per plan (trimmed ≤ 60 s, FLAC) | `data/bronze/animalclap/`, `data/bronze/insectset/` | B | 40–70 min |
| E2c | `python -m ooty_data birdclef --workers 6` | ≤ 600 auxiliary bird clips + 150 Western Ghats soundscapes | `data/bronze/birdclef/` | B | 20–40 min |
| E3 | `python -m ooty_data esc50` | Repo archive, class regrouping table | `data/bronze/esc50/` | B | 5 min |
| E4 | `python -m ooty_data wcs --workers 16` | Frames per plan | `data/bronze/wcs/images/` | C | 15–30 min |
| E4b | `python -m ooty_data lila --datasets swg,small_animals --workers 16` | Bengal monitor + Asian mammals (SWG); herps in real trap frames (Small Animals) | `data/bronze/swg/`, `data/bronze/small_animals/` | C | 10–20 min |
| E5 | `python -m ooty_data inat --workers 4` | ~25 Indian mammal/reptile/amphibian species × ≤ 120 photos + unknowns + demo species | `data/bronze/inat/` | C | 20–30 min |
| E6b | `python -m ooty_data gbif status` / `gbif fetch` | Polls the job; downloads and unzips when `SUCCEEDED`; records DOI | `data/bronze/gbif/<key>/` | A | 2 min once ready |
| E7 | `python -m ooty_data iucn` | Category for every matched species | `data/bronze/iucn/` | A | 5–10 min |
| E8 | `python -m ooty_data dem` | Elevation for unique coordinates | `data/bronze/dem/elevation.parquet` | A | 5–15 min |
| E9 | `python -m ooty_data smartwilds` | Picks the 24 h overlap window, downloads only those files | `data/bronze/smartwilds/` | A | 10–15 min |
| E10 | `python -m ooty_data weights` | Downloads and verifies model weights; records revisions | `models/` + `data/manifests/models.parquet` | B, C | 15–30 min |
| E11 | `python -m ooty_data adaption estimate` → `invent` → `adaptive` → `translate` | Sponsor corpora (see `sources/D8`) | `data/bronze/adaption/` | D | background |
| — | `python -m ooty_data checks` | All acceptance checks (`06`) | `data/review/checks.md`, exit code ≠ 0 on FAIL | A | 5 min |
| — | `python -m ooty_data health` | Builds the dashboard's data-health file | `data/gold/app/data_health.json` | A | 1 min |
| E12 | `python -m ooty_data organiser --path <dir>` | Organiser-data intake (see `sources/O1`) | `data/bronze/organiser/<ts>/` | All | 2 h time box |

Make targets wrap the same commands: `make doctor metadata splits audio noise images registry priors smartwilds weights adaption checks health`.

## Schedule (4 people, from the start of extraction; est. at ~50 Mbps)
| Time | A (data / eval) | B (audio) | C (vision) | D (Adaption / UI) |
|---|---|---|---|---|
| 0:00–0:20 | E0; **E6a submit** | E0 | E0; start E10 (vision models) | E0; E11 estimate |
| 0:20–0:50 | E1 → E1b names + splits | E3 ESC-50; E10 audio models | E10 BioCLIP 2, MegaDetector | E11 invent runs |
| 0:50–1:00 | **Team sign-off** on `review/splits.md` and `review/name_flags.csv` (everyone, 10 min) | | | |
| 1:00–2:00 | E9; E6b when ready → E7 → E8 | E2 BirdCLEF | E4 WCS; E5 iNat | E11 adaptive data once E6b lands |
| 2:00–2:15 | `checks` + `health` | decode check (in `checks`) | decode check | E11 translate |
| 12:00 | **E12 organiser data — everyone, 2-hour time box** | | | |

## When a step fails
1. Read the last lines of `data/logs/<step>.jsonl` and `data/state/<step>.retry.jsonl`.
2. Fix the cause (credentials, disk, network), then rerun with `--retry-failed` — completed files are skipped.
3. If a source is down, use its fallback (`07-risks-and-fallbacks.md`) and note it in `data/review/checks.md`.

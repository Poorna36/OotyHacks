# D1 — BirdCLEF 2024 (Kaggle): auxiliary birds + Western Ghats soundscapes

| Owner | Steps | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| B (A for metadata + splits) | E1 (metadata), E2c (audio) | ≈ 1 GB | Competition rules; each clip keeps its Xeno-canto licence; **never re-host** | Kaggle token + rules accepted |

> **Role changed in Dataset Plan v5.** Birds are **non-target**. BirdCLEF no longer provides known or unknown species. The audio targets come from D10 (AnimalCLAP frogs/mammals/insects) and D11 (InsectSet459).

## Why we still use it
1. **Auxiliary outliers:** real Western Ghats forest audio is full of birds. Up to 60 bird species × 10 clips teach the heads that birdsong is "biological, not one of our targets" (outlier exposure), so birds are neither labelled as a known frog nor discarded as noise.
2. **8,444 unlabelled 4-minute soundscapes from Western Ghats sites.** This is the only real local soundscape audio we have. Frogs, insects and mammals call at dusk and night. We use 150: 120 for self-training and clustering, 30 for the soundscape explorer demo.

## What is in it
| File | Content |
|---|---|
| `train_metadata.csv` | One row per clip: `primary_label` (eBird code), `secondary_labels`, `type`, `latitude`, `longitude`, `scientific_name`, `common_name`, `author`, `license`, `rating`, `url`, `filename` (`<primary_label>/XC<id>.ogg`) |
| `eBird_Taxonomy_v2021.csv` | eBird code → scientific/common name, family, order |
| `train_audio/<primary_label>/XC<id>.ogg` | Clips, 32 kHz OGG |
| `unlabeled_soundscapes/<id>.ogg` | 8,444 soundscapes, 4 min each, 32 kHz |

## What we take
- `train_metadata.csv` (E1).
- Auxiliary bird clips listed in `data/manifests/plan_audio.parquet` after E1b: ≤ 60 species × 10 = **≤ 600 clips** (birds are a different class from every target, so no genus filtering is needed).
- 150 soundscapes chosen with the seed: 120 `soundscape_train`, 30 `soundscape_demo`.

## Method
```bash
# E1 — metadata
kaggle competitions download -c birdclef-2024 -f train_metadata.csv -p data/bronze/birdclef/meta
# E2c — one file at a time from the plan (the module does this with the Kaggle Python API, 6 workers)
kaggle competitions download -c birdclef-2024 -f train_audio/asbfly/XC134896.ogg -p data/bronze/birdclef/audio/asbfly
```
- Python: `KaggleApi().competition_download_file("birdclef-2024", file_name, path=...)`.
- A file may arrive zipped (`<name>.zip`): unzip, delete the zip, then verify.
- Soundscape names: list `unlabeled_soundscapes/` with `competition_list_files` and its page token (verify that listing reaches all 8,444; fallback: list once inside a Kaggle notebook and save the list as `config/soundscape_list.txt`).
- Verify every file with `soundfile.info`: 32 kHz, duration > 0.

## Manifest fields
`item_id` = `XC<id>` (soundscapes: file stem) · `species_raw` = `primary_label` · `scientific_name` · `group_id` = `author` · `licence` from the `license` column (normalised: `CC-BY-NC-SA-4.0`, …) · `attribution` = `author` + Xeno-canto URL · `lat`/`lon` · `duration_s`, `sample_rate` · `role` = `aux` or `soundscape_*`.

## Checks
All planned files `ok` (≥ 95 % per role); decode at 32 kHz.

## Fallbacks
- Throttled: 3 workers.
- No Kaggle access at all: BirdSet (Hugging Face) for auxiliary birds. Soundscapes have no substitute, so the demo then uses SmartWilds audio (D9).

## Verify on first run
Soundscape listing reaches 8,444 · whether single-file downloads arrive zipped · per-file rate.

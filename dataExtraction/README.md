# dataExtraction — how we pull, record and check every dataset

Ooty Hacks 2026 · Mission 02 — Beyond the Canopy. Companion to Blueprint v4 and `../frontendDocs/`.
These docs define the extraction layer exactly enough that a person **or an AI agent** can build and run it without guessing. Nothing has been downloaded yet.

## Read in this order
| # | File | What it is |
|---|---|---|
| 01 | `01-overview.md` | Scope, sources, sizes, principles |
| 02 | `02-credentials-and-setup.md` | Accounts and keys, `.env`, machine setup (RTX 5050), disk, folders |
| 03 | `03-runbook.md` | Steps E0–E12 with exact commands, owners, order and timing |
| 04 | `04-names-and-splits.md` | Name matching and the exact species-split algorithm (the decision point) |
| 05 | `05-layout-and-manifests.md` | Folder layout, manifest schema, logs, resuming, politeness, licences, secrets |
| 06 | `06-acceptance-checks.md` | Pass/fail checks and the `data_health.json` the dashboard shows |
| 07 | `07-risks-and-fallbacks.md` | What can go wrong and what we do |
| 08 | `08-extractor-code-spec.md` | How the `ooty_data` package is built: modules, CLI, tests, agent rules |
| — | `sources/*.md` | One spec per source (D1–D12, models, organiser data) |
| — | `config-examples/*.yaml` | Draft `sources.yaml` and `splits.yaml` (copy to `../config/`) |
| — | `Beyond the Canopy — Data Extraction Plan (for review).pdf` | The reviewed 6-page plan these docs expand (shared outside git) |

> **Species scope (Dataset Plan v5, `../docs/DATASET_PLAN_v5_Wildlife.md`):** targets are **mammals, reptiles and amphibians** (camera-visible) plus **insects** (audio). Birds are non-target: auxiliary outliers + Western Ghats soundscapes only.

## Sources at a glance
| ID | Source | Spec | Owner | Size (est.) |
|---|---|---|---|---|
| D1 | BirdCLEF 2024 (Kaggle): **auxiliary birds + Western Ghats soundscapes** | `sources/D1-birdclef-2024.md` | B | ≈ 1 GB |
| D2 | ESC-50 (GitHub) | `sources/D2-esc50.md` | B | 0.6 GB |
| D3 | GBIF registry, Nilgiris box | `sources/D3-gbif-registry.md` | A | ≈ 0.3 GB |
| D4 | WCS Camera Traps (LILA) | `sources/D4-wcs-camera-traps.md` | C | ≈ 1 GB |
| D5 | iNaturalist photos: Indian mammals, reptiles, amphibians (via GBIF) | `sources/D5-inat-endemics.md` | C | ≈ 1 GB |
| D10 | **AnimalCLAP audio: frogs, mammals, insects** (main audio source) | `sources/D10-animalclap-audio.md` | B | ≈ 2–3 GB |
| D11 | **InsectSet459** (Orthoptera + cicadas) | `sources/D11-insectset459.md` | B | ≈ 0.5 GB (subset) |
| D12 | **LILA SWG + Small Animals** camera traps (Bengal monitor, herps in traps) | `sources/D12-lila-swg-small-animals.md` | C | ≈ 0.5 GB |
| D6 | IUCN categories via GBIF | `sources/D6-iucn.md` | A | KB |
| D7 | Elevation (Open-Meteo / Copernicus DEM) | `sources/D7-dem-elevation.md` | A | MB |
| D8 | Adaption corpora (sponsor) | `sources/D8-adaption-corpora.md` | D | MB |
| D9 | SmartWilds 24 h slice (core) | `sources/D9-smartwilds.md` | A | ≈ 0.45 GB |
| M1 | Model weights | `sources/M1-model-weights.md` | B, C | ≈ 4 GB |
| O1 | Organiser data (12:00) | `sources/O1-organiser-data.md` | All | ? |

## Status markers used in these docs
- Plain facts were checked live on 19 Dec 2026 (GBIF counts, WCS species counts, SmartWilds file counts, model files on Hugging Face, ESC-50 classes).
- **(verify)** marks anything not yet confirmed; the first run of E0/E1 confirms it and the owner updates the doc.
- **(est.)** marks estimates (sizes, times).

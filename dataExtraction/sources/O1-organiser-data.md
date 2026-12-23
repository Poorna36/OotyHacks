# O1 — Organiser data (released at 12:00)

| Owner | Step | Size | Licence | Time box |
|---|---|---|---|---|
| Everyone (A leads) | E12 | Unknown | Organiser terms — keep inside the team | **2 hours** (12:00–14:00) |

## What the problem statement says we will get (§3)
Wildlife acoustic recordings · environmental noise recordings · camera-trap imagery · species reference and taxonomic information · acoustic signal features (tables) · ecological and environmental metadata. It warns of incomplete records, inconsistent formats, unlabelled observations, imbalanced species and misleading environmental signals.

## Principle
The organiser data goes through **the same pipeline** (manifest → names → checks → silver → gold → API). Only a thin adapter per file type is new. When it lands it becomes the **primary** data; D1–D12 become the reference bank, extra training data and our benchmark.

## Steps and timing
| Time | Step | Command / action | Output |
|---|---|---|---|
| 12:00–12:10 | Copy as-is, read-only, with hashes | `python -m ooty_data organiser --path <dir> --stage copy` | `data/bronze/organiser/<ts>/`, `manifests/organiser.parquet` |
| 12:10–12:25 | Inventory | `--stage inventory`: type by extension **and** magic bytes; counts and sizes per category | `review/organiser_inventory.md` |
| 12:25–12:50 | Profile | `--stage profile`: audio (sample rate, duration, channels, silence %); images (size, EXIF time, greyscale, blur); tables (columns, types, missing %, duplicates, candidate keys, species / time / lat / lon / elevation columns) | `review/organiser_profile.md` |
| 12:50–13:20 | Adapters | Fill `config/organiser_map.yaml` (column → manifest field, label column, species column, noise flag); write a small adapter only where the YAML can't express it | manifests per category |
| 13:20–13:40 | Names + checks | `names --source organiser`, `checks` (same rules; species-reference table matched against GBIF and our names) | flags, checks |
| 13:40–14:00 | Hand-off | Embeddings on the RTX 5050 start (B, C); FE switches the API to gold mode with organiser data | dashboard intake card shows each stage |

## Mapping rules
| Organiser item | Becomes |
|---|---|
| Wildlife recordings | Audio observations; labelled ones → known training/eval for the organiser species list; unlabelled → soundscape pool |
| Environmental noise recordings | `noise` role (the noise gate and noise-subspace removal use these first, ESC-50 second) |
| Camera-trap images | Image observations (same quality and empty-frame handling as WCS) |
| Species reference / taxonomy | The authority for display names; matched to GBIF keys; drives the known set for the organiser data |
| Acoustic feature tables | Tabular modality (`tabular` in the fusion), joined by recording ID |
| Ecological metadata | Site, habitat, elevation, time → ecology prior and trends |

## Rules
- Never edit the copied files; all cleaning happens in silver with a reason per change (shown on Data health).
- Keep our frozen v5 splits (AnimalCLAP/InsectSet audio, WCS/SWG/iNat images) for the benchmark numbers; organiser data is evaluated with its own labels (and the organisers' protocol, if they give one).
- If a format is unexpected, profile it first and write the smallest adapter that fills the manifest; don't build a general solution in the time box.
- Report what was messy (missing %, duplicates, inconsistent labels) — that is the requirement-4A story.

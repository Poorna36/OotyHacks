# D11 — InsectSet459: insect sounds (Orthoptera + cicadas)

| Owner | Steps | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| B | E1 (annotations), E2 (audio subset) | full set 83.7 GB; **our subset ≈ 0.5 GB** | CC-BY 4.0 / CC0 per file (no NC, no ND); credit recordists | None (HF token recommended) |

## Why we use it
Crickets, katydids and cicadas dominate night-time forest soundscapes. Insects are a **target taxon in audio** (Dataset Plan v5). They are also where unknown species are most likely: Open-Insect estimates ~80 % of insect species are undescribed.
InsectSet459 (Scientific Data, 2026): **26,298 files, 226.6 h, 459 species — Orthoptera 310 + Cicadidae 149**, with a train/validation/test annotation CSV. Zenodo v1.1 (Feb 2026) adds temperature data where available.

## What we take
- The annotation CSV (E1) → species table for E1b (insect quota in `04` §2).
- Audio for the selected insect known species (cap 40), insect unknowns (cap 25) and non-target insect auxiliaries (cap 10). **Never download the full 83.7 GB.**

## Method
```python
from huggingface_hub import snapshot_download
# annotations first
snapshot_download("academic-datasets/InsectSet459", repo_type="dataset",
                  local_dir="data/bronze/insectset/meta", allow_patterns=["*.csv", "README*"])
# then only the planned files
snapshot_download("academic-datasets/InsectSet459", repo_type="dataset",
                  local_dir="data/bronze/insectset/audio", allow_patterns=planned_paths)
```
Fallback: Zenodo record (DOI 10.5281/zenodo.7072196, v1.1 record 18554693) per-file download.

## Manifest fields
`item_id` = file stem · `species_raw` · order (Orthoptera/Hemiptera) · family · `group_id` = recordist if present (verify column) · `licence` per file · `attribution` · `duration_s`, `sample_rate` · `role`, `split`.

## Checks
All planned files `ok` · decode · licence on every row · insect species don't overlap AnimalCLAP Insecta duplicates (same recording in both → keep one; compare by hash and duration).

## Verify on first run
HF mirror folder layout and CSV column names · recordist column · overlap with AnimalCLAP insects.

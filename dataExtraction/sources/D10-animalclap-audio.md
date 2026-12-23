# D10 — AnimalCLAP audio: frogs, mammals, insects (main audio training source)

| Owner | Steps | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| B (A for metadata + splits) | E1 (metadata), E2 (audio) | metadata ≈ 300 MB; audio ≈ 2–3 GB after trimming | Per recording, mostly CC-BY-NC(-SA/-ND); some CC-BY / CC0; **never re-host** | None (HF token recommended) |

## Why we use it
The AnimalCLAP dataset (ICASSP 2026) lists ~700k animal recordings from iNaturalist and Xeno-canto, each with full taxonomy, licence and a direct `download_url`. It is the largest single source of **frog, mammal and insect** vocalisations. Counts checked live on 19 Dec 2026:

| Class | Recordings | Species | Use |
|---|---|---|---|
| Amphibia | 42,139 | 557 | Target |
| Mammalia | 11,322 | 350 | Target (exclude Chiroptera) |
| Insecta | 18,970 | 298 | Target + auxiliary |
| Reptilia | 114 | 16 | Too few: reptiles are image-only (exception: reserved gecko test-unknown) |
| Aves | 628,468 | 6,023 | Not used (birds come from D1 as auxiliary) |

Indian species are scarce (e.g. Asian common toad 93, *Fejervarya* 381, *Funambulus* 104, muntjac 75, wild boar 33, sambar 14, Indian bullfrog 10, *Raorchestes* 8). So the audio known set is global frogs, mammals and insects, and Indian species with few clips become test-unknowns or few-shot demos (`04` §2).

## What is in it
| File (HF dataset `risashinoda/animalclap-dataset`) | Content |
|---|---|
| `all_metadata.csv` (298,798,842 bytes) | `scientific_name, common_name, class, order, family, genus, taxonomy_path, inat_taxon_url, recording_id, source (inat/xc), split, license, file_name, download_url, source_page_url, date, quality_grade` |
| `species_traits.csv` | Trait labels per species (activity pattern, habitat, …), also used by the taxonomy/traits head |
| `train.csv`, `validation.csv`, `test.csv` | AnimalCLAP's own splits. **Ignored**: we build ours in E1b |

## Method
```bash
# E1 — metadata (checked live)
curl -L -A "$OOTY_USER_AGENT" -o data/bronze/animalclap/meta/all_metadata.csv \
  https://huggingface.co/datasets/risashinoda/animalclap-dataset/resolve/main/all_metadata.csv
curl -L -A "$OOTY_USER_AGENT" -o data/bronze/animalclap/meta/species_traits.csv \
  https://huggingface.co/datasets/risashinoda/animalclap-dataset/resolve/main/species_traits.csv
# E2 — one file per planned row from its download_url (4 workers, polite, resumable)
python -m ooty_data animalclap --workers 4
```
- Filter: `class ∈ {Amphibia, Mammalia, Insecta}`, `order != Chiroptera`. Also keep the Reptilia rows matching the reserved gecko test-unknown (`reserved_only_classes`). Prefer `source == inat` (static iNaturalist URLs). Xeno-canto rows may need an API key since Oct 2025 (reported), so use them only if needed.
- Formats vary (wav, mp3, m4a): decode with `ffmpeg`/`librosa`, **trim to ≤ 60 s**, store as FLAC at the original sample rate. Resample per model later (Perch 32 kHz/5 s; AnimalCLAP 48 kHz/10 s).
- **Recordist for grouped splits:** the metadata has no recordist column. Fetch observers in batches from the iNaturalist API (`/v1/observations?id=<id1,id2,…>`, up to 200 ids per call, ≤ 1 request/s) using the observation id from `source_page_url`. Fallback: group by observation.

## Manifest fields
`item_id` = `recording_id` (+ file index) · `species_raw` = `scientific_name` · class/order/family/genus · `group_id` = recordist (or observation) · `licence` = `license` (normalised) · `attribution` = recordist + `source_page_url` · `recorded_at` = `date` · `duration_s`, `sample_rate`, `trimmed` · `role`, `split` from the plan.

## Checks
≥ 95 % of planned files `ok` per role · 100 % decode · no bats · no recordist in two splits of one species · every row has a licence.

## Verify on first run
iNat static URLs download without auth · share of Xeno-canto rows that need a key · iNat observer lookup rate limits.

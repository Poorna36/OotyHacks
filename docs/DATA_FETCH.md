# Data Fetching & Data Strategy

Companion to the team's *Data Extraction Plan* (E0–E12). This file gives the **exact sources** (checked live on 19 Dec 2026), the **commands**, how each source maps to the **organiser data**, and the **train / test strategy**.

---

## 1. Train / test strategy (decision)

**Proposal under discussion:** train on our own public data, use the organiser data as the test set, and keep some of our own test data too.

**Verdict: good idea, with one change.** Use the organiser data **twice**: first as a pure test, then a small part of it for adaptation.

| Phase | Data | Purpose | Reported as |
|---|---|---|---|
| **A. Before 12:00** | Public data per [Dataset Plan v5](DATASET_PLAN_v5_Wildlife.md) (AnimalCLAP frog/mammal/insect audio, InsectSet459, WCS/SWG/Small-Animals camera traps, iNat India photos, ESC-50, GBIF), split train / val / **our test** | Build and tune the whole pipeline; pick open-set scores and thresholds on *our* val-unknowns | "In-domain results" |
| **B1. 12:00, zero-shot** | **All** labelled organiser data, model unchanged | Honest generalisation to unseen sites, hardware and species | **"Transfer results"** (the headline robustness slide) |
| **B2. 12:00, adapted** | Organiser data split **by site / recorder / camera**: ~20–30 % adaptation, ~70–80 % **held-out organiser test** | Retrain the light heads, noise gate and calibration on the adaptation part only | **"Adapted results"** on the held-out organiser test |

### Why not use their data *only* as a test
1. **Label-space mismatch.** Their species will probably differ from our ~25 known mammals, reptiles, amphibians and insects. Without adaptation, every one of their species becomes "unknown". That shows open-set behaviour, but known-species accuracy (a judging criterion) would be near zero.
2. **Their noise is different.** Their recording hardware and environmental-noise clips are the best training data for the noise gate (Blueprint §8: retrain it first).
3. **"Acoustic signal features" (a table)** exists only in their data, so its head can't be trained in advance.
4. **The judges probably score on their distribution,** possibly on a hidden test set.

The B1 → B2 comparison becomes a strong story: *"Zero-shot on your data: X. After 5–10 labelled examples per species, which takes minutes with frozen encoders: Y."* That is the Discovery Loop idea applied to the whole dataset.

### Rules that keep it honest
- **Split organiser data by group** (site, recorder, camera, date), never by random file. Otherwise near-duplicate frames and windows leak between adaptation and test.
- **Never tune thresholds or calibration on the organiser test part.**
- If they mark some species as unknown, or we create unknowns with the Blueprint §5 rules, those species **never** enter adaptation.
- **Leakage check first:** organisers often build datasets from public sources (ESC-50, Xeno-canto/BirdCLEF, LILA). Before anything else, match their files against our training files (SHA-256, perceptual hash, embedding cosine > 0.98). Overlapping items are removed from *our* training for B1, and the overlap is reported.
- If their data is mostly **unlabelled**, it feeds self-training (T8) and clustering (T13), and we test on whatever labelled part exists.
- Keep **our own test split** in every phase. It is the control that shows whether adaptation broke anything.

---

## 2. Organiser data categories → our public stand-ins
| PS2 category (section 3) | Public stand-in we train on now | Format we expect from organisers | Intake adapter (12:00) |
|---|---|---|---|
| Wildlife acoustic recordings | **AnimalCLAP** frog/mammal/insect clips + **InsectSet459** + GBIF India sounds + **SmartWilds** audio (birds only as auxiliary; BirdCLEF Western Ghats soundscapes) | wav/mp3/ogg/flac, any sample rate, ± labels CSV | Resample per model (32 kHz/5 s Perch; 48 kHz/10 s AnimalCLAP) → embeddings |
| Environmental noise recordings | **ESC-50** (abiotic/human classes) | Clips ± noise-type label | Retrain the noise gate first |
| Camera-trap imagery | **WCS** + **SWG** + **Small Animals** (herps) camera traps (LILA), iNat India photos, **SmartWilds** camera traps | jpg/png ± boxes/labels, EXIF time | MegaDetector → crops → BioCLIP 2; sequences by 10 s gap |
| Species reference & taxonomy | **GBIF backbone** + AnimalCLAP taxonomy paths + `species_traits.csv` | CSV of names / ranks | GBIF name matching; flag fuzzy/synonym matches |
| Acoustic signal features | Our own extracted features (SNR, peak frequency, MFCC stats) as a schema stand-in | CSV of numeric features per clip | LightGBM head → third evidence source |
| Ecological & environmental metadata | **GBIF Nilgiris** occurrences + **DEM** elevation + IUCN | CSV: site, lat/lon, time, habitat, weather | Join on site/time; fill missing elevation from DEM |

**Design rule:** every loader writes to the **same `Observation` schema** (F1). The organiser data then goes through the same pipeline. Only the adapter at the start changes.

---

## 3. Before you start (one-time)
```bash
cd ~/Downloads/OotyHacks
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install kaggle huggingface_hub python-dotenv requests tqdm pandas pyarrow duckdb pandera \
            soundfile librosa pillow imagehash open_clip_torch transformers \
            bioacoustics-model-zoo PytorchWildlife cleanlab onnxruntime
cp .env.example .env          # fill it in; .env is git-ignored
```
**Accounts:**
- **Kaggle:** create an API token → `~/.kaggle/kaggle.json` with `chmod 600`, **and accept the BirdCLEF 2024 rules** on the competition page. Without the rules accepted, downloads return 403.
- **GBIF:** account with a verified email.
- **Hugging Face:** a read token.
- **Adaption:** API key (sponsor track).

Package versions seen live: `bioacoustics-model-zoo` 0.14.2 · `PytorchWildlife` 1.3.1 · `speciesnet` 5.0.6.
Disk: ≥ 20 GB free.

---

## 4. Fetch steps (Extraction Plan order)

> **v5:** target species are mammals, reptiles, amphibians and insects ([Dataset Plan v5](DATASET_PLAN_v5_Wildlife.md)). Birds are auxiliary only.

### E1 — Metadata first (decides the splits)
```bash
mkdir -p data/bronze/{animalclap,insectset,birdclef,wcs,swg,smallanimals,esc50,gbif,inat,smartwilds} data/manifests data/logs
# AnimalCLAP metadata (≈ 300 MB; one row per recording with taxonomy, licence and download_url) — checked live
curl -L -A "ooty-hacks-research/0.1" -o data/bronze/animalclap/all_metadata.csv \
  https://huggingface.co/datasets/risashinoda/animalclap-dataset/resolve/main/all_metadata.csv
curl -L -A "ooty-hacks-research/0.1" -o data/bronze/animalclap/species_traits.csv \
  https://huggingface.co/datasets/risashinoda/animalclap-dataset/resolve/main/species_traits.csv
#   → filter class ∈ {Amphibia, Mammalia, Insecta}, drop Chiroptera, prefer source == inat (plus reserved gecko calls as a test-unknown)
# InsectSet459 annotation CSV (Hugging Face mirror academic-datasets/InsectSet459, or Zenodo v1.1)
# LILA taxonomy mapping (which camera-trap datasets hold which species)
curl -A "ooty-hacks-research/0.1" -o data/bronze/lila_taxonomy.csv https://lila.science/public/lila-taxonomy-mapping_release.csv
# BirdCLEF 2024 metadata — only for the auxiliary birds + Western Ghats soundscapes
kaggle competitions download -c birdclef-2024 -f train_metadata.csv      -p data/bronze/birdclef
# WCS camera traps: species counts + COCO-CT metadata (checked live)
curl -A "ooty-hacks-research/0.1" -o data/bronze/wcs/wcs_specieslist.csv \
  https://storage.googleapis.com/public-datasets-lila/wcs/wcs_specieslist.csv
curl -A "ooty-hacks-research/0.1" -o data/bronze/wcs/wcs_camera_traps.json.zip \
  https://storage.googleapis.com/public-datasets-lila/wcs/wcs_camera_traps.json.zip
# ESC-50 metadata
curl -o data/bronze/esc50/esc50.csv https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv
```
**E1b** = name matching (`api.gbif.org/v1/species/match?name=…`) + split building + team sign-off (Blueprint §5).

### E2 — Target audio: frogs, mammals, insects (per manifest)
- **AnimalCLAP rows:** download each `download_url` (iNaturalist static URLs; 4 workers; polite; resumable). Trim to ≤ 60 s and store as FLAC. Keep the licence + attribution columns.
- **InsectSet459:** pull only the selected species' files from the HF mirror (`snapshot_download(..., allow_patterns=[...])`); the full set is 83.7 GB.
- **E2b — GBIF India sounds** for the Indian test-unknowns: `occurrence/search?taxonKey=<key>&datasetKey=50c9509d-22c7-4a22-a47d-8c48425ef4a7&mediaType=Sound&country=IN`.

### E2c — Auxiliary birds + Western Ghats soundscapes (BirdCLEF 2024)
```bash
# ≤ 60 bird species × 10 clips (non-target biological outliers), one file at a time from the manifest
kaggle competitions download -c birdclef-2024 -f "train_audio/<label>/<XC_id>.ogg" -p data/bronze/birdclef/train_audio/<label>
# 150 unlabelled soundscapes (fixed seed): 120 for self-training, 30 held back for the demo
kaggle competitions download -c birdclef-2024 -f "unlabeled_soundscapes/<file>.ogg" -p data/bronze/birdclef/soundscapes
```
Fallback if 403 or throttled: the full zip overnight (≈ 23 GB, reported), or BirdSet on Hugging Face filtered to the BirdCLEF 2024 species.

### E3 — ESC-50 noise bank
```bash
git clone --depth 1 https://github.com/karolpiczak/ESC-50 data/bronze/esc50/repo
```
Regroup: abiotic/human → noise. Animal classes 0–9 (dog, pig, cow, **frog 4**, cat, **insects 7**, sheep; rooster/hen/crow are birds → non-target) and **crickets (13)** → biological probes; chirping_birds (14) → non-target biological. Licence CC BY-NC 3.0: fine for research, don't re-host.

### E4b — SWG + Small Animals camera traps (v5)
- **SWG Camera Traps** (Vietnam/Laos): Bengal monitor + Asian-forest mammals, for real trap frames of an Indian reptile.
- **California / Ohio / Indiana Small Animals:** reptiles and amphibians in real camera-trap frames, used for herp val-unknowns, outlier exposure and testing the photo→trap domain gap.
- Same method as WCS: COCO JSON from LILA → sample per species across locations, at most 2 frames per sequence. Check each dataset's licence on its LILA page.

### E4 — WCS camera-trap frames
- Unzip the COCO-CT JSON → join images ↔ annotations ↔ categories.
- Sample per species across locations, at most 2 frames per sequence. Add 300 empty + 300 night/IR frames.
- Image URLs: `https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/<file_name>` (16 workers; AWS/Azure mirrors listed on lila.science as fallback).
- Western Ghats species counts (live): muntjac 4,895 · wild boar 1,398 · sambar 617 · leopard 470 · elephant 325 · tiger 321 · leopard cat 246 · palm civet 185 · dhole 185 · small Indian civet 88 · gaur 3. Empty: 591,874.

### E5 — iNaturalist photos of Indian mammals, reptiles and amphibians (via GBIF)
v5 expands this from 4 endemics to the ~25 species in [Dataset Plan v5 §3.4](DATASET_PLAN_v5_Wildlife.md) (100–150 photos each; all have enough research-grade photos from India except the Discovery Loop demo species).
```
GET https://api.gbif.org/v1/occurrence/search?taxonKey=<key>&datasetKey=50c9509d-22c7-4a22-a47d-8c48425ef4a7
    &mediaType=StillImage&country=IN&license=CC0_1_0&license=CC_BY_4_0&license=CC_BY_NC_4_0&limit=300
```
(`50c9509d-…` = iNaturalist research-grade observations.) Take one "large" photo per observation and store the rights holder + licence. Run the name-trap check first (Nilgiritragus vs Hemitragus, Bos gaurus vs B. frontalis, Muntiacus muntjak vs M. vaginalis).

### E6 — GBIF Nilgiris registry (submit first, it runs in the background)
```bash
curl -u "$GBIF_USER:$GBIF_PWD" -H "Content-Type: application/json" \
  -X POST https://api.gbif.org/v1/occurrence/download/request -d '{
  "creator":"'"$GBIF_USER"'","notificationAddresses":["'"$GBIF_EMAIL"'"],"sendNotification":true,
  "format":"SIMPLE_CSV",
  "predicate":{"type":"and","predicates":[
    {"type":"within","geometry":"POLYGON((76.2 11.1, 77.15 11.1, 77.15 11.75, 76.2 11.75, 76.2 11.1))"},
    {"type":"equals","key":"HAS_COORDINATE","value":"true"},
    {"type":"equals","key":"OCCURRENCE_STATUS","value":"PRESENT"}]}}'
# → returns a download key; poll GET /v1/occurrence/download/<key>; then fetch .../request/<key>.zip ; record the DOI
```

### E7 / E8 — IUCN + elevation
- IUCN: `GET https://api.gbif.org/v1/species/<key>/iucnRedListCategory` (cache; don't redistribute).
- Elevation: `GET https://api.open-meteo.com/v1/elevation?latitude=..&longitude=..` (up to 100 points per call, ~1 call/s; coordinates rounded to 0.001°). Responds live.

### E9 — SmartWilds (paired audio + camera; checked live)
SmartWilds is split across a **collection**:
| Repo | Content |
|---|---|
| `ABC-Center/smartwilds_metadata` | Darwin Core events/occurrences for all modalities, `media_manifest.csv`, checksums |
| `imageomics/thewilds_bioacousticmonitors` | Song Meter audio (wav) |
| `imageomics/thewilds_cameratraps` | Camera-trap images |
| `imageomics/thewilds_drones` | Drone video (not needed) |

File names already contain timestamps (e.g. `SM001_20250630_195900.wav`, `NSCF0002_250630121802_0022.JPG`), so the EXIF fallback in the Extraction Plan is **not needed**.
```python
from huggingface_hub import snapshot_download
snapshot_download("ABC-Center/smartwilds_metadata", repo_type="dataset", local_dir="data/bronze/smartwilds/meta")
# choose the 24 h window with most camera triggers covered by audio, then:
snapshot_download("imageomics/thewilds_bioacousticmonitors", repo_type="dataset",
                  local_dir="data/bronze/smartwilds/audio", allow_patterns=["*20250701_*"])   # example window
snapshot_download("imageomics/thewilds_cameratraps", repo_type="dataset",
                  local_dir="data/bronze/smartwilds/camera", allow_patterns=["*250701*"])
```
Check the repo paths against `media_manifest.csv` before the real pull (`--limit 2` smoke test).

### E10 — Model weights (checked live on Hugging Face / PyPI)
| Model | Source |
|---|---|
| Perch 2.0 | `bioacoustics-model-zoo` (downloads on first use) |
| BioCLIP 2 | HF `imageomics/bioclip-2` (open_clip) |
| MegaDetector v6 | `PytorchWildlife` (pick an MIT/Apache variant) |
| AnimalCLAP | HF `risashinoda/animalclap` + GitHub `dahlian00/AnimalCLAP` (+ base `laion/clap-htsat-unfused`) |
| AnimalCLAP traits | HF dataset `risashinoda/animalclap-dataset` → `all_metadata.csv` / `species_traits.csv` |
| BioLingual | HF `davidrrobinson/BioLingual` |

### E11 — Adaption corpora (sponsor track)
Run `estimate=True` first; the free plan caps Invent at 5k rows per request. Corpora: explanation pairs, preference pairs, Adaptive Data on the raw GBIF registry, Tamil versions.

### E12 — Organiser data at 12:00
Same manifest + profiler → §2 adapters → **§1 strategy B1, then B2**.

---

## 5. Checks before training
Same as the Extraction Plan §7:
- ≥ 95 % downloaded per role
- 100 % of files decode
- 100 % of rows have a licence
- split integrity
- 0 cross-split duplicates
- GBIF row count within ±5 % of 748,666
- Ooty elevation ≈ 2,236 m
- Data Health v0 shown to the team

**New:** the leakage check between organiser data and our training data (§1).

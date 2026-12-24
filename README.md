# VANA: Visual and Acoustic Nature Analysis

**Ooty Hacks 2026 · Mission 02 "Beyond the Canopy" · Bonus mission "The Ghost Population"**

[![ci](https://github.com/Poorna36/OotyHacks/actions/workflows/ci.yml/badge.svg)](https://github.com/Poorna36/OotyHacks/actions/workflows/ci.yml)

VANA identifies wildlife from sound recordings and camera-trap photos, and it can say **"I don't know this animal"**. Most tools give every clip the nearest name they know. VANA names a species only when the evidence is strong, groups the animals it does not know, and ranks them for a scientist to check.

| Answer | Meaning |
|---|---|
| **Known** | One species, named because the evidence is strong |
| **Ambiguous** | Several candidates, or the sound and the photo disagree |
| **Unfamiliar** | An animal, but not one the models know |
| **Noise** | Wind, rain, an engine or an empty frame |

**Contents:** [Model weights](#model-weights) · [Quick start](#quick-start) · [Test results](#test-results) · [How it works](#how-it-works) · [Using the API](#using-the-api) · [Project structure](#project-structure) · [Development](#development) · [Limits](#limits)

## Model weights

The weights are too large for git. **[Download our trained models (4.8 MB)](https://github.com/Poorna36/OotyHacks/releases/download/models-c48668222f/ooty-models-c48668222f.zip)** from the [release page](https://github.com/Poorna36/OotyHacks/releases/tag/models-c48668222f), or get everything with one command:

```bash
make models          # or: python backend/get_models.py
```

It downloads about 2.4 GB the first time, puts every file in its place and checks it against `backend/config/models.lock.json`. Run it again after each `git pull`: only changed files are downloaded.

| Model | Job | Size | Licence | Link |
|---|---|---|---|---|
| VANA trained models | Name photos and sounds, kind of noise, location check, likely family | 4.8 MB | This repository | [Download](https://github.com/Poorna36/OotyHacks/releases/download/models-c48668222f/ooty-models-c48668222f.zip) |
| MegaDetector v6 | Finds the animal in a photo | 234 MB | CC-BY-4.0 | [Download](https://zenodo.org/records/15398270/files/MDV6-yolov9-e-1280.pt?download=1) |
| BioCLIP 2 | Describes the animal | 1.7 GB | MIT | [Download](https://huggingface.co/imageomics/bioclip-2/resolve/2957b322090f9cb17ae72c71981c7218a28d81e0/open_clip_model.safetensors) |
| Perch 2 (ONNX) | Describes the sound | 409 MB | Apache-2.0 | [Download](https://huggingface.co/justinchuby/Perch-onnx/resolve/da88bf8c37c0b3068fc706fe509f633b9fbd28c1/perch_v2.onnx) |

To install the zip by hand, extract it in the repository's main folder. The Ghost Population results are not included, because they are made from the organisers' data.

## Quick start

### With Docker

```bash
git clone https://github.com/Poorna36/OotyHacks.git && cd OotyHacks
docker compose up --build
```

Open <http://localhost:8000/analyze>. The first start downloads the models. For an NVIDIA card, use `docker compose -f compose.yaml -f compose.gpu.yaml up --build`.

### Without Docker

You need Python 3.12, Node 24 or newer and `ffmpeg`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.lock      # dashboard and API
pip install -r requirements.lock              # the models (CUDA 12.8)
(cd frontend/web && corepack pnpm install && corepack pnpm run build:api)
make models
make api-real                                 # http://127.0.0.1:8000
```

| Command | What it starts |
|---|---|
| `make api-real` | Real models for your own files; made-up sample data on the other pages |
| `make demo` | Everything with real data (needs the prepared `data/` folder) |
| `make api-fixtures` | Sample data and stand-in models: no downloads needed |
| `make writer` | Optional: a small local language model (Ollama) that words the results of new uploads |

Once installed, VANA **works without the internet**: `make offline-check` runs it with every outside connection blocked.

## Test results

All results are on held-out data: no recordist and no camera in these tests was used in training. "Unknown" animals are species the models were never taught.

### Species identification

| Test | Best guess right | Right when it gives a name | Unknown animals wrongly named | Noise or empty frames caught |
|---|---|---|---|---|
| **Sound**, 20 species (484 recordings, 240 unknown, 304 noise) | 89.7% | **98.9%** | 8.3% | 93.4% |
| **Camera-trap photos**, 25 species (579 photos, 137 unknown, 135 empty) | 84.5% | **98.7%** | 2.2% | 80.0% |
| **Nilgiri photos** (428 photos, 69 unknown) | 96.3% | **99.5%** | 0% | not tested |

VANA holds back when it is unsure. It names 59% of the known sounds, 53% of the known camera-trap photos and 90% of the known Nilgiri photos. The rest become "ambiguous" or "unfamiliar". The photo model was trained twice and both versions were scored on the same test photos.

### Field test

A separate test on data not used to train or tune the models ([full results](reports/field_test/summary.json)).

| 893 camera-trap photos, 251 cameras | All | Day | Night |
|---|---|---|---|
| Right when it gives a name | 98.0% (287 of 293) | 204 of 207 | 83 of 86 |
| Known animals named correctly | 53.8% | 59.6% | 43.5% |
| Unknown animals wrongly named | 4.2% (10 of 240) | 3 of 156 | 7 of 84 |
| Empty photos caught | 90.8% | 92.5% | 87.5% |

| 340 animal calls mixed with field noise | Right when it gives a name | Known animals named correctly | Unknown animals wrongly named |
|---|---|---|---|
| No noise added | 97 of 100 | 54.5% | 2 of 162 |
| Call 10 dB louder | 75 of 77 | 42.1% | 0 of 162 |
| Call 5 dB louder | 64 of 65 | 36.0% | 0 of 162 |
| Equally loud | 56 of 57 | 31.5% | 0 of 162 |

In noise, VANA names fewer animals. It does not guess more.

A forest microphone mostly records nothing, so the sound model also learned from raw forest recordings that people had listened to. The test uses microphones that took no part in training:

| Raw forest sound | Empty recordings called noise | Recordings with an animal kept |
|---|---|---|
| France, one-minute recordings | 62 of 76 (before: 15) | 72 of 73 (before: 73) |
| Germany, 5-second clips | 209 of 221 (before: 26) | 69 of 116 (before: 115) |

No species was named in any of them. Longer recordings work better: a faint call in a 5-second clip is easily taken for noise.

### Sound and photo together

These are **simulated pairs**: a real recording and a real photo of the same species, not of the same moment.

| Named correctly | Photo alone | Sound + photo |
|---|---|---|
| All pairs | 63.9% | **77.0%** |
| Muntjac (30 recordings) | 67.9% | 89.0% |
| Wild boar (14 recordings) | 56.5% | 56.5% |
| Sambar (3 recordings) | 58.9% | 57.3% |

The gain comes from muntjac. When the two show different animals, the answer is "ambiguous" in 44% of pairs and a wrong name in 0.5%.

### Ghost Population

Is a species really gone from a site, or was it only missed? Scored on 2,400 labels from 60 sites, each left out of the model that was scored on it.

| | VANA | Best simple rule | Seen at least once |
|---|---|---|---|
| Presence called correctly | **92.0%** | 82.5% | 74.2% |

The average error of a population trend falls from 0.147 as seen to 0.053 after correction. The field plan covers 19 sites within the budget of 30 units.

## How it works

```
recording ─ Perch 2 ───────────────── sound model ─┐
                                                   ├─ fusion ─ answer ─ place and season check ─ explanation
photo ─ MegaDetector ─ BioCLIP 2 ──── photo model ─┘              └─ unfamiliar finds ─ groups ─ ranked list
```

- **Models.** Perch 2, MegaDetector and BioCLIP 2 are used as published. We trained small models on top of them.
- **Fusion** weighs the sound and the photo by how clear and how sure each one is, and measures how much they disagree.
- **Location check.** A name is withdrawn when no wild record of the species lies within 500 km of the upload.
- **Discovery.** Unfamiliar animals are grouped by likeness and ranked by novelty, recurrence, place and signal quality.
- **Ghost Population** estimates true presence from repeated surveys, noise, obstruction and habitat.
- **Explanations** are written with [Adaption](https://adaptionlabs.ai) Adaptive Data from the stored facts only. A checker refuses any text with a number, species or place that is not in those facts: 460 of 487 passed. A refused text is replaced by a plain template. Adaption does not train or score the models.

## Using the API

```bash
curl -F file=@photo.jpg http://localhost:8000/api/analyze        # returns a job id
curl http://localhost:8000/api/jobs/<job>                        # when done, "result_ref" holds the observation
curl http://localhost:8000/api/observations/<result_ref>
```

For a sound and a photo of the same moment, send both: `-F file=@call.wav -F file=@photo.jpg`. A location is optional: `-F lat=11.4 -F lon=76.7`.

| Input | Accepted |
|---|---|
| Sound | WAV, OGG, FLAC or MP3; 1 to 60 seconds; up to 25 MB |
| Photo | JPEG or PNG; up to 10 MB |

**Species it can name**

- **Photos (25):** sambar, wild boar, muntjac, Asian elephant, tiger, Asian palm civet, pig-tailed macaque, stump-tailed macaque, masked palm civet, crab-eating mongoose, ferret-badger, hog badger, silver pheasant, red junglefowl, great argus, sun bear, brush-tailed porcupine, red-cheeked squirrel, Malayan tapir, Asiatic golden cat, Nilgiri tahr, Nilgiri langur, gaur, bonnet macaque, Indian giant squirrel
- **Sounds (20):** sambar, muntjac, wild boar, palm squirrel, golden jackal, Asian tree squirrel, Asian common toad, cricket frog, Asian bullfrog, whipping frog, green tree frog, Günther's frog, two-spotted cricket, field cricket, tree cricket, mole cricket, *Mecopoda* katydid, black cicada, min-min cicada, *Platypleura* cicada

## Project structure

```
backend/          API, data pipeline and the served models
  api/              FastAPI server
  ooty_data/        data download, cleaning and the dashboard's tables
  ooty_photo/       photo model            ooty_audio/   sound model
  ooty_ghost/       Ghost Population       ooty_models/  live analysis, fusion, discovery
  ooty_place/       location check         ooty_taxon/   likely family
  config/           settings and the model lock file
  tests/            backend tests
frontend/web/     React dashboard
ooty_ml/          research pipeline, with config/, reports/ and tests/
```

## Development

| Command | What it does |
|---|---|
| `make test` | Backend, data and model tests |
| `make lint` | Code style for all Python code |
| `corepack pnpm verify` (in `frontend/web`) | Type check, lint, tests and build of the website |
| `make train` then `make eval` | Train the served models, then score them on the held-out data |
| `make snapshot` | A copy of the dashboard that needs only a browser |

The data is not in the repository. To rebuild it, copy `.env.example` to `.env`, fill in the keys, and run `make metadata names splits audio noise images registry priors`, then `make pipeline`. Before `make train`, also run `python -m ooty_audio field` and `python -m ooty_audio embed field` (with `PYTHONPATH=backend`): raw forest recordings from [HearTheSpecies and BE-Ambient](https://zenodo.org/records/21907058) (CC BY-NC-SA 4.0) and [Risoux](https://zenodo.org/records/10701274) (CC BY-SA 4.0), about 5.5 GB to download.

The results above come from `make eval`, except the field test. `ooty_ml` is a separate research pipeline: its results in `reports/` are not the served models' results.

## Limits

- "Unfamiliar" means "not one of the species these models know". It is a reason to look, not a new species. The published networks underneath may have met some of these species in their own training.
- Close relatives of known species are harder: 14.4% of those unknown sounds were wrongly named, against 0% for distant ones.
- Night photos are weaker than day photos, and small, distant animals are often called empty.
- Raw sound from other regions may still be called "unfamiliar" too often: all 300 one-minute SmartWilds recordings (Ohio, summer) were, and their labels cannot say which held no animal.
- Sound does not yet help with wild boar or sambar, and rare species have few test recordings.
- The simulated pairs show that the fusion rules work, not how often sound and photo would meet in a real forest.

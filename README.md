# Beyond the Canopy — Multimodal Biodiversity Discovery

Ooty Hacks 2026 · Mission 02

A platform that analyses wildlife audio, camera-trap images and ecological data. It does four things:
- recognises known species
- flags unknown biological observations without forcing them into a known class
- separates environmental noise from real signals
- clusters unknowns into recurring patterns, then ranks them for scientific investigation with evidence-based explanations

## Quickstart

**Python 3.12 or 3.13.** Not 3.14: `bioacoustics-model-zoo` requires `<3.14`, and because pip
resolves all-or-nothing a single incompatible pin aborts the whole install.

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.lock                 # pinned, 236 packages
pnpm install --frozen-lockfile --dir frontend/web
```

`ffmpeg` is also needed for audio decoding. It is a **binary**, not a pip package:
`apt-get install ffmpeg` · `brew install ffmpeg` · `winget install Gyan.FFmpeg`.

Run the dashboard with bundled fixtures — no datasets or model weights required:

```bash
make api-fixtures     # http://127.0.0.1:8000
```

With real data and weights in `data/` and `models/`:

```bash
make weights          # one-off download (the only step that needs the network)
make train            # fit the photo, sound and Ghost Population models
make eval             # score them -> data/gold/ml/metrics.json
make demo             # the demo laptop configuration
```

Or with Docker, which bundles `ffmpeg` and pins Python 3.12:

```bash
docker build -t ooty . && docker run --rm -p 8000:8000 ooty
docker build --target ghost -t ooty-ghost .      # Ghost Population only, no ML stack
```

**Everything runs offline by default** (`OOTY_OFFLINE=1`): the model loaders read `models/` and
never reach the network, so a missing weight is a clear error rather than a silent download. Only
the download targets above opt out. See `.env.example` for credentials and settings.

| File | What it is |
|---|---|
| `requirements.txt` | direct dependencies, grouped and commented — edit this |
| `requirements.lock` | full pinned transitive set — install this |

## Documentation

**Start here**

| Doc | Purpose |
|---|---|
| [RULES.md](RULES.md) | How everyone works in this repo. Read before changing anything |
| [docs/PS2_Analysis_Report.md](docs/PS2_Analysis_Report.md) | The problem statement, broken down |
| [docs/STRATEGY.md](docs/STRATEGY.md) | Winning approach, differentiators, demo script, future scope |
| [docs/PLAN.md](docs/PLAN.md) | Build plan, phases, team split |

**Building**

| Doc | Purpose |
|---|---|
| [docs/features/](docs/features/) | Feature specs F1–F8 |
| [backend/backendDocs/](backend/backendDocs/) | API contract, ML boundary, runbooks (BE) |
| [frontend/frontendDocs/](frontend/frontendDocs/) | Frontend plan, design system, data contract, spec cards (FE) |
| [REQUESTS.md](REQUESTS.md) · [frontend/web/REQUESTS.md](frontend/web/REQUESTS.md) | Cross-area asks: root for backend/ML, the second for frontend |

**Data and models**

| Doc | Purpose |
|---|---|
| [docs/dataExtraction/](docs/dataExtraction/README.md) | Extraction overview, credentials, runbook, acceptance checks |
| [docs/DATA_FETCH.md](docs/DATA_FETCH.md) | Dataset sources, fetch commands, train/test strategy with organiser data |
| [docs/DATASET_PLAN_v5_Wildlife.md](docs/DATASET_PLAN_v5_Wildlife.md) | Species scope: mammals, reptiles, amphibians, insects; sources with live counts; splits |
| [docs/TRAINING_STEPS.md](docs/TRAINING_STEPS.md) | Research pipeline training, step by step (T0–T17) |

**Research and review**

| Doc | Purpose |
|---|---|
| [docs/research.md](docs/research.md) | The team's shared research notes — each person edits only their own section (RULES § 2) |
| [docs/research/](docs/research/00_Research_Index.md) | Research papers by topic |
| [docs/current_research_op_suggestions.md](docs/current_research_op_suggestions.md) | Existing tools, forest-department technology, affected groups |
| [docs/ALIGNMENT_Blueprint_v4.md](docs/ALIGNMENT_Blueprint_v4.md) | How the docs map onto Blueprint v4 + the Data Extraction Plan; review items |
| [QA_AUDIT.md](QA_AUDIT.md) | Full-repository QA review: what was verified by execution, what was fixed, what is still open |

## Features
| ID | Feature |
|---|---|
| F1 | Data preprocessing & integration |
| F2 | Acoustic species recognition |
| F3 | Camera-trap species recognition |
| F4 | Multimodal fusion & ecological plausibility |
| F5 | Open-set recognition & novelty detection |
| F6 | Self-supervised pattern discovery & clustering |
| F7 | Ecological intelligence & explainability |
| F8 | Interactive dashboard |

## Models and where the numbers come from
The dashboard serves the models in `backend/`: `ooty_photo` (camera traps and photos), `ooty_audio` (sounds) and `ooty_ghost` (Ghost Population), joined by `ooty_models` (live analysis, fusion, discovery, export). Their numbers come only from `make eval`, which writes `data/gold/ml/metrics.json` with the git commit, config, split and seed, and they are what the Trust page shows. The root `ooty_ml/` folder is a separate research pipeline; its results in `reports/` are not the served models' and are not quoted as the product's (RULES § 7.8).

Checks: `make lint`, `make test` (backend, then the data/ML tests; those that need PyTorch run only where it is installed) and `pnpm verify` in `frontend/web`. CI runs the same on every push and pull request (`.github/workflows/ci.yml`).

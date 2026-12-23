# 02 — Credentials and setup

## 1. Accounts and keys
| Key | Needed for | Required? | How to get it | Where it goes | Who |
|---|---|---|---|---|---|
| **Kaggle API token** + **BirdCLEF 2024 rules accepted** | D1 auxiliary birds + Western Ghats soundscapes; possibly Perch 2.0 weights (verify) | Required | kaggle.com → Settings → API → *Create New Token* (downloads `kaggle.json`). Then open kaggle.com/competitions/birdclef-2024 → *Rules* → accept. Without the rules, downloads fail with 403 | `~/.kaggle/kaggle.json` (chmod 600) **or** `KAGGLE_USERNAME` + `KAGGLE_KEY` in `.env` | Everyone who handles audio (at least A and B) |
| **GBIF account** | D3 download with a DOI | Required (fallback exists) | gbif.org → Login → Register → verify the email | `GBIF_USER`, `GBIF_PWD`, `GBIF_EMAIL` | A |
| **Adaption API key** | D8 | Required for the sponsor track | From the organisers / Adaption dashboard; check credits; Invent caps a request at 5k rows on the free plan | `ADAPTION_API_KEY` | D |
| **Hugging Face read token** | D9, M1 | Recommended (public repos work without; avoids rate limits) | huggingface.co → Settings → Access Tokens → *Read* | `HF_TOKEN` | A, B, C |
| Xeno-canto API key | — | Not needed | — | `XC_API_KEY` (optional) | — |

No key: LILA (public bucket), ESC-50 (GitHub), GBIF search / species / IUCN-category API, iNaturalist photos (via GBIF), Open-Meteo.

## 2. The `.env` file
The template is `../.env.example` (repo root). Copy it to `../.env` and fill it in. `.env` and `kaggle.json` are git-ignored. Never paste keys into chat, commits, screenshots or slides.
```bash
cd ~/Projects/WORK/ooty && cp .env.example .env && chmod 600 .env
```
Settings in the same file: `OOTY_DATA_DIR=./data`, `OOTY_MODELS_DIR=./models`, `OOTY_WORKERS=8`, `OOTY_SEED=2026`, `OOTY_USER_AGENT=ooty-hacks-research/0.1` (generic — no personal details).

## 3. Machine setup (RTX 5050)
- The RTX 5050 is a Blackwell GPU with 8 GB VRAM: it needs **NVIDIA driver ≥ 570** and a **CUDA 12.8 (cu128) PyTorch build**. Extraction itself needs no GPU; the GPU matters for embeddings (M1 models) and live analysis.
- Downloads can run on any machine with a fast connection; copy `data/` and `models/` to the RTX 5050 laptop (or an SSD) afterwards.

```bash
cd ~/Projects/WORK/ooty
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install kaggle huggingface_hub python-dotenv requests tqdm pyyaml pandas pyarrow duckdb pandera \
            soundfile librosa pillow imagehash open_clip_torch transformers bioacoustics-model-zoo cleanlab pytest ruff
python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)"   # expect the RTX 5050 and 12.8
```
Pin the resulting versions with `pip freeze > requirements.lock` once everything installs.

## 4. Disk
| Item | Size (est.) |
|---|---|
| Data (D1–D12, Dataset Plan v5) | ≈ 6 GB |
| Model weights (M1) | ≈ 4 GB |
| `.venv` with CUDA PyTorch | ≈ 6 GB |
| Headroom (silver/gold, embeddings, logs) | ≥ 5 GB |
| **Free space needed** | **≥ 20 GB** |

## 5. Folder layout (created by E0)
```
ooty/
  .env  .env.example  .gitignore
  config/sources.yaml  config/splits.yaml        # copied from dataExtraction/config-examples
  ooty_data/                                     # extractor package (see 08)
  data/bronze/<source>/  data/silver/  data/gold/
  data/manifests/  data/review/  data/logs/  data/state/
  models/
  dataExtraction/  frontendDocs/                 # docs
```
Details of every folder: `05-layout-and-manifests.md`.

## 6. Before the clock starts (checklist)
- [ ] Kaggle tokens + BirdCLEF 2024 rules accepted (A, B at least): still needed for auxiliary birds + Western Ghats soundscapes
- [ ] GBIF account verified (A)
- [ ] Adaption key + credit balance (D)
- [ ] Hugging Face read tokens (A, B, C): AnimalCLAP metadata (≈ 300 MB), InsectSet459, SmartWilds, model weights
- [ ] RTX 5050: driver ≥ 570, PyTorch cu128 sees the GPU, ≥ 20 GB free
- [ ] Organisers confirm pre-downloading public data is allowed
- [ ] Decide where downloads run (home connection vs venue)

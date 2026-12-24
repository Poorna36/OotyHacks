# RULES — Ooty Hacks 2026 · Mission 02 "Beyond the Canopy"

The rules everyone follows in this repo: **every teammate and every AI coding agent** (Claude Code, Codex, Cursor, Copilot…), in every folder: data, models, backend, frontend, docs.

**Precedence:** this file (section 0 first) → folder rules (`frontend/frontendDocs/agent-rules.md` → `frontend/web/CLAUDE.md`) → spec cards and source specs → anything else. If two rules conflict, stop and ask the owner of the area (section 2). The organisers' rules beat everything here.

---

## 0. Core working rules (set by Piyush — apply to every AI agent and every person)

1. **Progress logbook — `progress.md`, append-only, local only.** After every task (and at least once per working session), the AI appends a new entry at the **bottom** of `progress.md`, in the format below. It **never deletes, edits, reorders or rewrites** earlier entries, including its own. A mistake in an old entry is fixed by appending a new "Correction" entry that points to it.
   - **`progress.md` is never committed or pushed to GitHub.** It is in `.gitignore`; every person (and every AI session) keeps their own copy at the repo root on their own machine. Share progress in the team chat or a PR description, not by pushing the logbook.
   - Entry format:
     ```
     ## YYYY-MM-DD HH:MM — short title
     role: frontend | backend | integration
     - done:
     - checked:
     - not done / stubbed:
     - rules:
     ```
2. **No AI attribution or credentials in the repo.** The AI must never appear as an author or contributor:
   - no `Co-Authored-By:` trailers, no "Generated with …" lines, no AI names or emails in commits, PRs, code comments or docs;
   - never change `git config` (`user.name`, `user.email`), never commit with an AI or bot identity — commits use the human's own git identity;
   - never add an AI's tokens, API keys, account names or config files (e.g. agent settings folders) to the repo.
3. **Re-read the rules regularly.** The AI re-reads this file in full: at the start of every session, **every 10 prompts**, after any context reset or summary, and **before every commit or push**. Each time, it checks its recent work against the rules, fixes anything that breaks them, and notes "rules re-read, N issues fixed" in its next `progress.md` entry.
4. **Only relevant files go into the repo.**
   - **No stray docs:** no new markdown/notes/summaries/reports beyond `README.md`, unless a person asks for that specific document. The agreed docs already in the repo (`README.md`, `RULES.md`, `CLAUDE.md`, `AGENTS.md`, `docs/research.md`, `docs/dataExtraction/`, `frontend/frontendDocs/`, `backend/backendDocs/`, `docs/`) may be updated when the work changes them; nothing new is added next to them without a request.
   - **Never commit files that are bad practice to push:** `.env` and any secrets (`*.pem`, `*.key`, `kaggle.json`, tokens), datasets and model weights (`data/`, `models/`, `*.pt`, `*.pth`, `*.onnx`, `*.npy`), dependency and build folders (`node_modules/`, `.venv/`, `dist/`, `build/`), caches (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.ipynb_checkpoints/`), logs (`*.log`), OS/editor junk (`.DS_Store`, `Thumbs.db`, `.idea/`, `.vscode/`), local agent settings (`.claude/`, `*.local.*`), the local logbook (`progress.md`, rule 1), screenshots and test output (`frontend/web/shots/`, `coverage/`, `playwright-report/`), and any file over 10 MB. `.gitignore` lists these; keep it up to date.
   - Run `git status` and read the staged file list before every commit.
5. **Stay in your lane: frontend or backend, not both.**
   - A person (or AI session) on the **frontend** works only in `frontend/` (`frontend/web/` and `frontend/frontendDocs/`).
   - A person (or AI session) on the **backend** works only in `backend/` and `docs/dataExtraction/`. Within the backend, `backend/ooty_models/` belongs to the ML owners (B, C); the backend owner reaches it only through `backend/backendDocs/03-ml-boundary.md`.
   - **Only someone explicitly assigned to integration** may change both sides, and they say so at the start of their `progress.md` entry ("role: integration"). Everyone else who needs something from the other side writes it in `REQUESTS.md` instead.
6. **The AI does not commit, push, merge or delete without a person asking** for that specific action. It never force-pushes and never rewrites history.
7. **The AI tells the truth about its work:** if tests failed or a step was skipped, it says so in its report and in `progress.md`. It never claims something works without having run it.
8. **No secrets or private data in prompts, logs or `progress.md`** — describe what was done, never paste keys, passwords, emails or raw organiser data.

---

## 1. Product rules (never break these)

These are what the judges score. Breaking one makes the project wrong, not just untidy.

1. **The bucket comes first. Never force a species name.** Every observation is exactly one of: Known species · Unfamiliar biological · Noise / false trigger · Ambiguous. For Unfamiliar and Ambiguous items, a species may appear only as "closest known: X, similarity 0.41 (threshold 0.62) — not a match" or as "candidates: A or B".
2. **Every claim shows its evidence:** the audio region, the image box, the ecology record, the taxonomy or the nearest references. No claim without something the user can click and check.
3. **Uncertainty is always visible:** a calibrated %, a High/Medium/Low band, and for Ambiguous items what would resolve them. Never a bare percentage.
4. **A missing modality is a normal state, not an error.** Its fusion weight is 0 and the UI says so.
5. **The ecology prior only flags. It never changes a bucket and never hides an observation.** A range anomaly might be the discovery.
6. **Test-unknown species stay sealed.** Never use them to train, tune, pick thresholds, choose models or design prompts. Validation-unknowns exist for that.
7. **Be honest about the data.** Simulated audio–image pairs are labelled "simulated" everywhere. Precomputed results are not presented as live. The leakage caveat goes on the slides: "unknown" means unknown to our trained heads, not necessarily to the pretrained encoders.
8. **No invented numbers.** Every number in the UI, slides or README comes from a file the pipeline wrote (`data/gold/…`, `metrics.json`) and can be regenerated by a script. Estimates are marked "(est.)", and unconfirmed facts are marked "(verify)".
9. **Adaption output is grounded and labelled.** Generated text may only state species, numbers and places present in its input evidence. Every generated row is marked synthetic. Shown explanations say "Written with Adaption, checked against the data".

---

## 2. Team and ownership

| Role | Person | Owns (only they merge changes here) |
|---|---|---|
| A — data and evaluation | *(name)* | `backend/ooty_data/` extraction (`core/`, `sources/`, `build/`), `backend/config/`, splits, manifests, `make eval`, `metrics.json`, `docs/dataExtraction/` |
| B — audio | *(name)* | `backend/ooty_audio/`: Perch embeddings, the sound head (known / ambiguous / unfamiliar / noise), noise handling |
| C — vision and fusion | *(name)* | `backend/ooty_photo/` (MegaDetector, BioCLIP 2, the photo head), `backend/ooty_models/` (live models, opinions, fusion and bucket rules, discovery, export), `backend/ooty_ghost/` (Ghost Population) |
| R — research stack (ML) | *(name)* | `ooty_ml/` (T0–T17 research pipeline), `reports/`, the root `tests/` for it: **not served** by the dashboard (§ 7.8) |
| D — Adaption and frontend lead (FE-1) | *(name)* | Adaption jobs, `frontend/web/` design system, shared components, i18n, story mode |
| BE — backend | *(name)* | `backend/api/` (including `backend/api/schemas.py` = the data contract), `backend/ooty_data/silver` + `backend/ooty_data/gold`, `backend/ooty_models_stub/`, media, snapshot, `backend/backendDocs/` |
| FE-2 — data-viz and API client | *(name)* | `frontend/web/src/lib/`, mocks, charts, live-analysis UI |
| Everyone | — | `docs/research.md`: each person edits only their own section |

**Changes that need more than one person:**
- **The data contract** (`backend/api/schemas.py`) changes only through BE, agreed with FE-2: FE-2 regenerates the types, BE updates the fixtures, tell the team.
- **The ML boundary** (`backend/backendDocs/03-ml-boundary.md`) changes only with both BE and the ML owner signing.
- **Fusion and bucket rules** change only through C, and `frontend/frontendDocs/05-fusion-and-buckets.md` is updated *first*, because the browser re-implements them.
- **Species splits** change only through A, with team sign-off and a new split hash.
- **Pinned dependency versions** change only through the area owner.

---

## 3. Repository layout

```
README.md  RULES.md  REQUESTS.md  Makefile  .env.example  .gitignore   (+ CLAUDE.md, AGENTS.md; progress.md is local only)
requirements.txt       # direct dependencies, grouped and commented
requirements.lock      # full pinned transitive set: what CI, Docker and the demo laptop install
Dockerfile  .dockerignore   # targets: `runtime` (API + dashboard), `ghost` (bonus mission, slim)
frontend/              # everything frontend                                    (FE-1, FE-2)
  web/                 #   React + TypeScript dashboard
  frontendDocs/        #   frontend plan, design system, data contract, spec cards
backend/               # everything Python; run commands from the repo root (make …)
  api/                 #   FastAPI: contract, routes, live analysis              (BE)
  ooty_data/           #   extraction + cleaning package                         (A, BE)
  ooty_models/         #   serving side: live API calls, opinions, fusion, discovery, export (B, C)
  ooty_audio/          #   served sound model: embeddings + heads                (B)
  ooty_photo/          #   served photo model: embeddings + heads                (C)
  ooty_ghost/          #   served Ghost model: parametric occupancy HMM          (C)
  ooty_models_stub/    #   fake ML interface for development                     (BE)
  config/              #   api.yaml, audio.yaml, photo.yaml, ghost.yaml, dashboard.yaml (A, BE)
  tests/  backendDocs/  pyproject.toml  requirements.lock                        (BE)
docs/                  # research and plans: research.md, dataExtraction/, features/, research/, …
ooty_ml/  reports/     # research stack (R): offline pipeline T0-T17 and its reports, run by hand, not served (§ 7.8)
tests/  pyproject.toml # tests for ooty_ml and the extraction code; requirements.lock = full ML lock (PyTorch CUDA)
config/                # extraction sources.yaml + splits.yaml (A)
.github/workflows/     # CI: backend, data/ML without PyTorch, frontend (§ 9)
data/   models/        # local only, git-ignored: never commit (at the repo root)
```

**Two Ghost implementations.** `ooty_ml/ghost/` (stacked GBM/HMM) writes `reports/ghost/` and is
research only (§ 7.8); `backend/ooty_ghost/` (parametric occupancy HMM) writes
`data/gold/ghost` and is what the dashboard serves. They are different models, not copies. Until they
are reconciled, say which one a number came from.

---

## 4. Git workflow

- **Remote:** `github.com/Poorna36/OotyHacks`. Local copy: `~/Projects/WORK/ooty`.
- **Branches:**
  - `main` = always runs the demo.
  - `research` = docs and research (merged into `main` at H0).
  - Work branches are `feat/<area>-<thing>`, `fix/<area>-<thing>` or `docs/<thing>`, created from `main`.
- **One task = one branch = one worktree = one agent session.** Example: `git worktree add ../ooty-feed -b feat/web-feed main`.
- **Merging:**
  - `git pull --rebase` before you push.
  - The area owner merges after review, with tests green.
  - Merge at the 2-hourly checkpoints, or sooner if the change is small.
- **Never** force-push `main` or `research`, rewrite shared history, or commit straight to `main` during the event (outside the merge step).
- **Commit messages:** conventional style, e.g. `feat(audio): prototype head`, `fix(api): cursor paging`, `docs(rules): …`. One logical change per commit. **No AI attribution trailers or footers.**
- **Never commit:**
  - `.env` or `kaggle.json`, or any key or token
  - `data/` or `models/`
  - audio or image datasets
  - organiser data
  - files over 10 MB
  - notebooks with outputs that contain data

  The `.gitignore` blocks the usual ones. Check `git status` before every commit.

---

## 5. Secrets, privacy and data protection

1. Keys live only in `.env` (copy `.env.example`). They are never pasted into chat, AI prompts, issues, commits, screenshots or slides.
2. **AI agents never open, print or edit `.env` or `kaggle.json`.** They read `.env.example` for variable names.
3. Requests to outside services use the generic User-Agent `ooty-hacks-research/0.1`, never names or emails.
4. **Organiser data stays inside the team.** Don't upload it to public services or paste raw rows into AI chats. Share schemas, profiles and summaries instead, unless the organisers' terms allow more.
5. **No photos of people:** camera-trap frames with a `human` annotation are excluded at download, and the detector's person boxes are never shown.
6. If a secret leaks into a commit: tell the team at once, revoke the key, then clean the history (the owner of the key does this).

---

## 6. Data rules

1. **Bronze is read-only.** Raw files stay exactly as downloaded. All cleaning happens in silver, with a reason recorded for each change.
2. **One manifest row per file:** hash, source, licence, attribution, split. If it isn't in the manifest, it doesn't exist.
3. **Licences travel with the data:**
   - Never re-host BirdCLEF or ESC-50 audio, or non-commercial (NC) photos.
   - Cite the GBIF download DOI.
   - Never redistribute IUCN data.
   - Credit WCS/LILA, SmartWilds, iNaturalist photographers and Xeno-canto recordists.
4. **Fixed seed `2026` everywhere.** The splits are frozen after the 10-minute sign-off, and their hash goes in the run record.
5. **Quarantine bad rows, never silently drop them.** They are counted on the Data Health page.
6. **Names:** keep every source name, its match type and the accepted GBIF key. Flagged matches need a person's decision. Display the eBird/IUCN name.
7. **Downloads are polite and resumable:** per-host limits, backoff on 429/5xx, `.part` files, a retry list. Always run `--limit 2` first.
8. When you confirm a "(verify)" item, update its doc in the same commit.

---

## 7. Machine-learning rules

1. **Encoders stay frozen** (Perch 2.0, BioCLIP 2, MegaDetector, AnimalCLAP/BioLingual). We train only small heads on cached embeddings, so retraining on organiser data takes minutes.
2. **Order matters:** calibrate first, then choose open-set scores and thresholds on validation-unknowns, then run the test-unknowns once for the reported numbers.
3. **Every reported metric comes from `make eval`** (the served models: `ooty_photo`, `ooty_audio`, `ooty_ghost`, then `ooty_models export` → `data/gold/ml/metrics.json`), which records the git commit (and whether the tree was dirty), config hash, split hash and seed. Near and far unknowns are always reported separately.
4. **Ablations are logged** (on/off, numbers, commit) in `metrics.json`. No ablation result is quoted unless it is logged.
5. **One GPU job at a time:** fp16, peak VRAM under 7 GB, models loaded once. Check the queue before you start a long run. The 7 GB figure assumes the 8 GB RTX 5050 demo laptop — **check the actual card before trusting it**: `make doctor` now reports total VRAM and warns when it is under the budget (an RTX 4050 laptop, for instance, has 6 GB and will run out). Whoever demos states which card they are on.
6. Record every model's revision (commit SHA or release) in the models manifest. Never "latest" without a recorded revision.
7. Before any model output reaches the UI, it passes the bucket rules in `frontend/frontendDocs/05-fusion-and-buckets.md`. No component may bypass them.
8. **Only the served models' numbers are the product's.** Numbers on slides, in the README or on the Trust page come only from `make eval` output of the served models. `reports/` holds research-stack (`ooty_ml/`) results: never quote them as the product's numbers.

---

## 8. Code standards

- **Python 3.12:**
  - type hints, `ruff` clean, `pytest` green
  - no network calls inside tests
  - config in YAML, secrets in `.env`, logs in JSONL
  - command-line tools run as `python -m <package> <command>`
- **Frontend:** follow `frontend/frontendDocs/agent-rules.md` (TypeScript strict, `pnpm verify`, tokens and shared components only, i18n, no CDN).
- **API:** the Pydantic models in `backend/api/schemas.py` are the contract. Every endpoint is typed and listed in `frontend/frontendDocs/04-data-contract.md`.
- Keep functions small and pure where possible, especially the split, fusion and metric code (they are tested against fixtures).

---

## 9. Definition of done (any task)

- [ ] The tests or verify command pass (`make test` · `pnpm verify`), and CI (`.github/workflows/ci.yml`) is green on the PR.
- [ ] The spec card's or source spec's acceptance criteria are met.
- [ ] The docs are updated if behaviour, a contract, a rule or a number changed.
- [ ] Numbers are cross-checked against the generated files (never typed by hand).
- [ ] UI work has screenshots attached (`pnpm shot <route>`).
- [ ] The area owner reviewed it (target: 10 minutes or less).
- [ ] Nothing secret or large is staged.

---

## 10. Rules for AI coding agents

1. Before writing anything, read this file, then your area's rules and the spec card or source spec for your task.
2. **Stay inside your folder or worktree.** Need a shared change? Add one line to `REQUESTS.md` in your area (who, what, why), work on with a local stub, and say so in your report.
3. **Don't invent:**
   - library APIs or function signatures (check the pinned version's docs)
   - data, numbers, citations, species facts or test results

   If you can't confirm something, write "(verify)" and say so.
4. Don't download datasets or model weights, or run long GPU jobs, unless your task says to. Never touch `.env`, keys or organiser raw data.
5. Don't push, merge or force anything. A person reviews and merges. No AI attribution in commits.
6. Keep diffs small and on-task. No drive-by refactors and no new dependencies without the owner.
7. Finish with a report: what you did, the files you changed, the test/verify output, anything stubbed or skipped, and open questions.
8. **How agents find these rules:** `CLAUDE.md` and `AGENTS.md` at the repo root (and in `frontend/web/`) are short pointers that tools load automatically. Keep them pointers; the rules themselves live only here and in the area rules.

---

## 11. Event-day rules

| When | Rule |
|---|---|
| Before the start | Accounts, keys and downloads done (see `docs/dataExtraction/02-credentials-and-setup.md`). Confirm with the organisers that pre-downloading public data is allowed |
| H0–H1 | Agree the data contract and the fusion rules; merge `research` into `main`; set up `frontend/web/` and `backend/ooty_data/` |
| Every 2 h (H2, H4, …) | Checkpoint: merge what passed review; `main` must build and pass the demo path; if it's red, everyone fixes it before new work; one-line status in the team chat |
| 12:00 | **Organiser data: everyone on it, 2-hour time box** (`docs/dataExtraction/sources/O1-organiser-data.md`) |
| H10 | First real gold export reaches the dashboard |
| H17 | Pick the hero observations together |
| **H19** | **Feature freeze:** bug fixes only, then the snapshot build, the backup demo video and the projector check |
| Last hour | No code changes. Slides, README, final push |

Blockers: say so in the team chat within 15 minutes, with what you tried. Decisions go into the relevant doc and the commit message, not only into chat.

---

## 12. Fair play

- Follow the organisers' rules. Pretrained models and public datasets are allowed only with credit; every source is listed in `docs/research.md` § P23 and on the slides.
- Show what is live, what is precomputed and what is simulated. Don't claim results we didn't measure.
- Respect licences and the privacy of everyone appearing in any data.

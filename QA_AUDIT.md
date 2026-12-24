# QA Audit — Beyond the Canopy

Ooty Hacks 2026 · Mission 02 · full-repository review

**Date:** 2026-12-24
**Scope:** `backend/`, `ooty_ml/`, `frontend/web/`, `tests/`, `docs/`, config and packaging
**Method:** every claim below was produced by running the code, not by reading it. Findings that could not be reproduced by execution are marked as such.
**Status:** audit complete; **D1–D6 and D8–D12 fixed in this branch**, D7 is a reasoned non-fix. Remaining work is in §10.

### Summary

| | Before | After |
|---|---|---|
| `backend/tests` | 164 passed, 6 failed — **suite could not collect on Windows at all** | **178 passed, 0 failed**, collects in full |
| `tests/` (ML + data) | 55 passed | 55 passed |
| Frontend tests | 18, all unit-level, **no route coverage, no cross-language check** | **58** — all 15 routes, plus fusion parity against the Python |
| Ruff · `pnpm verify` | clean | clean |
| Docker | never built | **both targets built and served** (§12) |

Twelve defects were confirmed, eleven fixed. Three further findings from a first pass were **retracted** as artifacts of auditing on unpinned libraries (§6). The Ghost Population pipeline reproduces its committed results **bit-exactly**, on the host and again inside a container (§7, §12); the bonus mission's numeric constraints were verified by execution (§4); and the bucket rules are now checked across both implementations (§13).

---

## 1. Verification boundary (read this first)

Not everything in this repository can be checked on a clean machine. Being explicit about which numbers are evidence and which are merely reported:

| Area | Status | Reason |
|---|---|---|
| Ghost Population (bonus mission) | **Independently reproduced** | Runs from the organiser CSVs plus pinned libraries. Re-run twice from scratch. |
| Audio / image metrics (`reports/val_final/`, `reports/val/`) | **Not verifiable here** | `data/` and `models/` are git-ignored and absent. |
| Backend, frontend, lint | **Executed** | Full suites run; results in §3. |

The audio and image numbers — bucket macro-F1 0.875 (audio) / 0.721 (image), unknown AUROC 0.894 / 0.897, ECE 0.040 / 0.026 — **were not validated by this audit**. They are not disputed either; there is simply no evidence available without `data/` and `models/`. Anyone presenting them should be able to regenerate them via `make eval` on a machine that still holds those directories.

### A note on environment-induced false alarms

A first pass ran on libraries *below* `requirements.lock` and produced three findings that turned out to be artifacts of the mismatch. They are listed in §6 and retracted. Everything in §5 was re-confirmed on the exact pinned versions. **Do not audit this repository without installing the lock first.**

---

## 2. Environment used

| Component | Version |
|---|---|
| Python | 3.14.5 (see D6 — the lock does not support this) |
| numpy / pandas / scipy / scikit-learn | 2.5.5 / 3.1.2 / 1.18.1 / 1.10.0 (pinned) |
| pydantic / fastapi | 2.14.4 / 0.168.3 (pinned) |
| lightgbm | 4.7.0 |
| Node / pnpm | 24.16.0 / 10.34.10 |
| OS | Windows 11 |
| `ffmpeg` | **not present** on the host — 4 backend audio tests skip; the Docker image installs it |
| Docker | 29.4.3, Linux containers (image Python 3.12.16, same library pins as the host) |

---

## 3. Test and lint results

All on the pinned stack. "Before" is the repository as found; "after" is with the §5 fixes applied.

| Suite | Before | After |
|---|---|---|
| `tests/` (ML + data) | 55 passed, 0 failed | **55 passed, 0 failed** |
| `backend/tests` | 164 passed, 6 failed, 2 skipped — **and only with `--ignore`: the suite could not collect** | **178 passed, 0 failed, 6 skipped**, collects in full |
| Frontend `pnpm typecheck` | clean | clean |
| Frontend `pnpm lint` (eslint) | clean | clean |
| Frontend `pnpm test` (vitest) | 18 / 18 passed | **58 / 58 passed** (15 routes + fusion parity) |
| `ruff check backend ooty_ml tests` | All checks passed | **All checks passed** |
| `ruff format --check backend` | 157 files already formatted | **160 files already formatted** |
| `pnpm install --frozen-lockfile` | clean — lockfile valid | clean |

The 4 audio-decode tests that needed the `ffmpeg` binary now skip cleanly rather than fail. `ffmpeg` is a system package, not a pip dependency; the Docker image installs it.

The 2 real failures that were present before (`test_demo_prep_flags_problems`, `test_intake_end_to_end`) are fixed as D2 and D4. The collection failure that hid the entire suite on Windows is fixed as D1.

---

## 4. Requirements coverage

Checked against the original PDFs, not against the team's summary.

### Main problem statement

All of §4 A–F, all six §5 dashboard views, and all seven §6 evaluation criteria map onto implemented code. The dashboard exposes 15 routes, covering the six required views with room to spare; every one is smoke-tested (§9).

`docs/PS2_Analysis_Report.md` is a faithful 1:1 expansion of the official statement with **no drift** — it can be trusted as a working reference.

### Bonus mission — The Ghost Population

Verified by execution, not by reading:

| Constraint | Result |
|---|---|
| Field-verification budget ≤ 30 resource units | **exactly 30 / 30** |
| At least two sites per region | **3 / 8 / 9 across the three regions** |
| BLIND sites analysed independently of hidden ground truth | **all 20 selected sites are BLIND; zero CAL overlap** |
| Core processing functions offline | satisfied by the package — **but see D5** |
| All five mission objectives | addressed |

---

## 5. Defects

**Status: D1–D6 and D8–D12 are fixed in this branch. D7 is a deliberate non-fix (reasoning below).**
Each entry keeps the original diagnosis so the fix can be reviewed against it.

After the fixes, on this machine: `tests/` **55 passed**; `backend/tests` **178 passed, 0 failed**,
and the suite now **collects in full on Windows**, which it previously could not do at all. Ruff
clean; `ruff format --check` 160 files. The cross-language fusion parity work is in §13.

Ordered by the cost of leaving them unfixed.

### D1 — One line disables the entire backend test suite on Windows — **FIXED**
**`backend/tests/api/test_gold_readonly.py:33`**

`os.geteuid()` is called at module scope inside a `@pytest.mark.skipif` decorator. It does not exist on Windows, so the module raises during collection, and pytest aborts the whole run — **all 41 backend test files, not just this one**.

```python
# current
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
# suggested
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file permissions")
```

### D2 — Demo-preparation crash on a Windows console — **FIXED**
**`backend/api/demo.py:169`** (emitted via `print()` at line 259)

The string `"needs ≥ 3 positive ids that exist in gold"` contains `≥` (U+2265). On a Windows console using the cp1252 code page this raises `UnicodeEncodeError`; the demo-prep thread dies, `prep.done` is never set, and callers block until timeout. `test_demo_prep_flags_problems` fails this way after waiting the full 120 s.

**If the demo laptop runs Windows, `make demo-check` breaks.** Fix by replacing `≥` with `>=`, or by forcing UTF-8 on the output stream. The docstring at line 6 contains a `≤` as well.

### D3 — POSIX-only import breaks the benchmark on Windows — **FIXED**
**`ooty_ml/bench.py:8`** — `import resource` is unguarded and does not exist on Windows, so `python -m ooty_ml bench` cannot run.

*Fix:* replaced with a `_peak_rss_gb()` helper that uses `resource` on POSIX and falls back to `psutil` (already pinned) on Windows, returning `None` if neither can report.

### D4 — Paths serialised platform-dependently, corrupting manifest identifiers — **FIXED**
**`backend/ooty_data/gold/organiser.py`** — surfaced as a `KeyError` in `test_intake_end_to_end`, but the underlying defect is larger than a failing test.

Five sites built identifiers with `str(Path)` instead of `.as_posix()`, so on Windows `item_id` came out as `wildlife_audio\Mystery frog\r3.wav` with backslashes. **Manifests built on Windows do not match manifests built on Linux** — joins silently miss and split hashes diverge. Lines 97, 140, 227, 249 and 261 now all use `.as_posix()`.

### D5 — The documented ghost command fails on a clean machine — **FIXED**
**`ooty_ml/cli.py`**

`main()` deliberately defers the ghost import with the comment *"tabular, needs no encoders or ML config"*, and the `ooty_ml.ghost` package genuinely imports with no heavy dependencies. But the **module-level** imports at the top of `cli.py` already pull `ooty_ml.t3_clean`, which imports `cleanlab`. The deferral is defeated:

```
$ python -m ooty_ml ghost --help
ModuleNotFoundError: No module named 'cleanlab'
```

This undercuts the bonus mission's *"core processing must function offline"* requirement.

*Fix:* the `t0`–`t17` imports moved inside `main()`, after the `ghost` and `ghost-adapt` early-returns. Verified — `python -m ooty_ml ghost --help` now works with only pandas/scipy/sklearn present. The `ghost` Docker target exists to keep this honest.

### D6 — `requirements.lock` cannot be installed on Python 3.14 — **FIXED**
`bioacoustics-model-zoo==0.14.2` requires `>=3.11,<3.14`. Because pip resolves all-or-nothing, the entire install aborts and **nothing** is installed. Meanwhile `pyproject.toml` declares:

```toml
requires-python = ">=3.12"   # no upper bound
```

The declared range permits a Python version the lock cannot satisfy. A judge or new teammate on current Python cannot set the project up.

*Fix:* `requires-python = ">=3.12,<3.14"`. The Python cap and its cause are documented at the top of `requirements.txt`, and the Docker image pins 3.12.

### D7 — Deprecation with a known removal date — **deliberately not fixed**
`LogisticRegression(C=…)` is deprecated in scikit-learn 1.10 and **removed in 1.14**.

Left alone on purpose. The lock pins scikit-learn 1.10.0, so nothing breaks today; the change would touch model hyperparameters in ML code owned by B and C; and the Ghost results were just verified to reproduce bit-exactly on the current pins. Trading that guarantee for a warning that fires on a version nobody is running is a bad deal before judging. Revisit at the next scikit-learn bump — `alpha = 1/C` is the documented equivalent.

### D8 — Two direct dependencies missing from the lock — **FIXED**
Found while deriving `requirements.txt` from the actual imports:

| Package | Imported by | Consequence |
|---|---|---|
| `pydantic-settings` | `backend/api/settings.py:11` | **the API cannot start** |
| `rapidfuzz` | `backend/ooty_data/silver/names.py:15` | taxonomy name matching fails |

Neither appeared in `requirements.lock`, so a clean `pip install -r requirements.lock` produced an environment that could not boot the API. This is narrower than — and should not be confused with — the retracted claim in §6: the lock's other 236 pins were correct. Both have been added.

### D11 — the runtime image shipped a mock-mode dashboard — **FIXED**

The Dockerfile ran `pnpm build`, which `package.json` defines as `vite build --mode mock`. That bakes the MSW service worker into the bundle: `mockServiceWorker.js` sits in `dist/` and `startMocks` is in the JS. The dashboard therefore **answers its own API calls from fixtures and never reaches the FastAPI server running in the same container** — even though that API works (`/api/overview` returns 200).

The consequence is quiet and bad: mount real `data/` and `models/`, set `OOTY_API_MODE=gold OOTY_MODELS=real`, and the UI would still show mock data, with no error anywhere. A Docker-based demo would have been showing fixtures.

*Fix:* the web stage now runs `pnpm build:api` (live mode), behind `ARG WEB_MODE=live`. `--build-arg WEB_MODE=mock` still produces the self-contained fixture image for a demo with no backend.

### D12 — RULES §7.5's VRAM budget does not fit the hardware — **FIXED**

RULES §7.5 sets the budget at *"peak VRAM under 7 GB"* on an RTX 5050, and `backendDocs/01` and `/06` both describe that card as having 8 GB. The machine this audit ran on is an **RTX 4050 Laptop with 6.0 GB**. A job tuned to peak just under 7 GB runs out of memory on it, and nothing in the project said so — `ooty_data/doctor.py` printed the VRAM figure as a passing check without comparing it to anything.

*Fix:* `doctor.py` gains `PEAK_VRAM_BUDGET_GB = 7.0` and a non-required `gpu_vram_budget` check that warns when the card is smaller than the budget, naming the remedies. RULES §7.5 and `backendDocs/03` now say the 7 GB figure assumes the 8 GB demo laptop and must be checked against the actual card.

Verified inside a GPU container: `RTX 4050 Laptop (6.0 GB)` vs `7.0 GB` → the warning fires.

**Whoever demos should run `make doctor` on the actual machine and say which card they are on.**

### D10 — `docker build .` built the wrong image — **FIXED**

Found by actually building it. `docker build -t ooty .` produced the **ghost** image, not the full platform: identical digest to `--target ghost`, 657 MB, and the log showed `[ghost 5/6]`. Docker builds the **last** stage when no `--target` is given, and `ghost` was last — so the Dockerfile's own *"runtime (default)"* comment was false, and anyone following the README would have got a 657 MB image with no API, no dashboard and no ML stack.

*Fix:* stage order is now `web-build → py-build → ghost → runtime`, with a comment at the top warning that reordering silently changes what a bare `docker build .` produces.

**This is the clearest argument in this report for running things rather than reading them.** The Dockerfile looked correct, was internally consistent, and was wrong.

### D9 — Model loading could silently reach the network at inference time — **FIXED**

The bonus mission requires core processing to function offline. Audited layer by layer:

| Layer | Network at runtime? |
|---|---|
| `backend/api/` (serving) | **None.** No `requests`/`httpx`/`urlopen` anywhere in the API package. |
| Adaption (the sponsor AI service) | **None at runtime.** `backend/ooty_data/sources/adaption.py` only checks the key exists; the API just reads a stored `source: "adaption" \| "template"` label. Generation happens during data prep. |
| `backend/ooty_data/sources/*` | Yes, and correctly so — GBIF, Kaggle, HF downloads are one-off extraction steps. |
| **Model loaders** | **Yes — this was the gap.** |

Two concrete problems:

1. **`ooty_ml/encoders.py::load_bioclip2`** fell through to `"hf-hub:imageomics/bioclip-2"` whenever the local snapshot was missing. With no connection that is a hang, not an error.
2. **`HF_HOME` / `TORCH_HOME` were never set on the inference path.** `ooty_data weights` downloads into `models/hf` and `models/torch`, but the loaders looked in the default user cache — so a machine that had already downloaded its weights could still try to fetch them again.

(`load_clap_model` was already correct with `local_files_only=True`, and `backend/ooty_photo/embed.py` already used `local-dir:` with no hub fallback.)

*Fix — an explicit toggle, offline by default:*

- `ooty_ml/runtime.py` gains `is_offline()` and `apply_offline_mode(models_dir)`. The latter points `HF_HOME`/`TORCH_HOME` at `models/` so the download and inference halves agree, and in offline mode sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `HF_DATASETS_OFFLINE`.
- `load_bioclip2` and `load_megadetector` call it. A missing weight in offline mode now raises a message naming the path and the command to fix it, instead of attempting a download.
- **`OOTY_OFFLINE` defaults to `1`.** Offline is the default state, not an opt-in — a demo should never block on the network.
- The Makefile's download targets (`weights`, `audio`, `images`, `noise`, `registry`, `priors`, `smartwilds`, `adaption`) opt out via an `ONLINE = OOTY_OFFLINE=0` prefix, so data extraction still works unchanged.
- Documented in `.env.example`; the Docker image sets `OOTY_OFFLINE=1`, `HF_HOME` and `TORCH_HOME`.

Verified: toggle parses `0/false/no/off/""` as online and everything else as offline; backend suite unchanged at 167 passed.

---

## 6. Retracted findings

Recorded so nobody re-raises them. All three were caused by auditing on libraries older than `requirements.lock`:

| Initially reported | Reality |
|---|---|
| `test_select_sites_is_optimal_and_feasible` fails | **Passes** on pinned pandas 3.1.2. Was an index-name regression in pandas 3.0.5. |
| OpenAPI snapshot is stale / contract drifted | **Passes** on pinned pydantic 2.14.4 + fastapi 0.168.3. Snapshot is correct. |
| `requirements.lock` is missing packages | **Mostly false**, and the reasoning behind it was wrong. The install had aborted because of the Python 3.14 cap (D6), not because of missing pins; `pandera`, `hdbscan`, `imagehash` and `cleanlab` were all present. Two genuine omissions were found later by a different method — see **D8** — but the other 236 pins were correct. |

---

## 7. Strengths

These are worth defending in the pitch, and worth not regressing.

**The core product rule is enforced structurally, not by convention.**
`backend/api/schemas.py:253` is a Pydantic validator that *raises* if `headline_species` is non-null for an `unfamiliar` or `ambiguous` bucket. The most heavily scored requirement in the problem statement — *"avoid forcefully classifying unfamiliar observations into predefined species categories"* — is made impossible to violate through the API. This is the single best decision in the codebase.

**Field-verification selection is provably optimal.**
`ooty_ml/ghost/decisions.py::select_sites` is an exact 0/1 knapsack solved as a MILP, with the budget and the per-region minimum as hard constraints that raise on infeasibility. Not a greedy heuristic. This directly answers *"optimise field-verification site selection under the available resource constraints."*

**CAL / BLIND discipline is clean.**
`reference_occupancy.csv` contains CAL rows only; `GroupKFold` splits over *sites* rather than rows; there is an explicit `assert not set(cal_sites.site_id) & blind_ids`; and per-fold BLIND predictions are aggregated into genuine uncertainty bands (`p_lo`, `p_hi`, `p_sd`). No leakage was found.

**The headline scientific claim is robust.**
SOUTH shows a naive W0→W3 trend of **+0.1325** (apparent biodiversity gain) but a corrected trend of **−0.024** — a sampling artifact masquerading as recovery. This reproduced across both independent runs, *including* the deliberately mismatched environment. It is the mission directive — *"discover what is truly disappearing, not merely what is no longer being detected"* — demonstrated with numbers.

**Results are bit-exactly reproducible.**
An independent re-run on the pinned stack matched the committed `reports/ghost/report.md` to the last digit: accuracy 0.8992, AUC 0.9607, log-loss 0.2626, Brier 0.0773, ECE 0.037, τ = 0.4, BLIND `genuine_loss` = 130, every trend count identical. RULES §1.8 ("no invented numbers") holds for the Ghost module — verified, not assumed.

**Baselines are reported honestly.**
`naive_any_detection` (0.7417) and `naive_two_detections` (0.8246) sit in the same table as the chosen model (0.8992). Model selection uses a *keep-if-better* rule with a 0.005 log-loss margin, which shows real awareness of selection noise.

**Code hygiene is excellent.** Ruff clean across ~35k lines of Python; 157 files correctly formatted; the frontend typechecks and lints clean under TypeScript strict.

---

## 8. Architecture concerns

### RESOLVED by RULES §7.8 — and the served model has now been verified

RULES §7.8 was added during this audit and settles the question below:

> *"Only the served models' numbers are the product's... `reports/` holds research-stack (`ooty_ml/`) results: **never quote them as the product's numbers**."*

**This changes which numbers may be presented.** The bit-exact figures verified in §7 (accuracy 0.8992, AUC 0.9607, BLIND `genuine_loss` 130) come from `ooty_ml/ghost/` → `reports/ghost/`, and are now **research-stack numbers that must not go on slides or the Trust page**.

So the served model — `backend/ooty_ghost/`, previously unverified by anyone — was run from scratch against the organiser CSVs. It passes the same mission constraints:

| Constraint | Served model (`backend/ooty_ghost`) |
|---|---|
| Budget ≤ 30 | **exactly 30 / 30**, 19 sites |
| ≥ 2 sites per region | **6 / 8 / 5** |
| BLIND only | **zero CAL overlap** |
| Offline | runs with no network |
| Converged | yes, 103 iterations |

And its held-out numbers are **a stronger story than the research stack's**:

| Measure | Value |
|---|---|
| Accuracy by region | CENTRAL 0.9125 · NORTH 0.91 · SOUTH 0.93 |
| Clear changes called in the right direction | **11 / 11** |
| Mean trend error, seen → corrected | 0.1467 → **0.0532** (2.8× better) |
| On flagged misleading trends, seen → corrected | 0.2167 → **0.0561** (3.9× better) |
| Truth inside the 90% interval | **93.3%** — well calibrated |

It also writes a full provenance record — `git_commit`, `git_dirty: false`, `config_sha256`, a per-file `input_sha256` for all six CSVs, and `seed: 2026`. That is RULES §1.8 enforced by construction.

**The two implementations independently agree:** research-stack `genuine_loss` = 130, served `probable_real_loss` = 131, on the same 2,400 BLIND predictions. Two different models — stacked GBM versus parametric occupancy HMM — landing one apart is a convergence result worth stating out loud.

### The original finding, kept for context: two unreconciled Ghost implementations

These are **not** duplicated code. They are two genuinely different models of the same problem:

| | `ooty_ml/ghost/` | `backend/ooty_ghost/` |
|---|---|---|
| Size | 1,107 lines | 1,274 lines |
| Approach | stacked `HistGradientBoostingClassifier` + logistic + HMM (`p_stack_ctx`) | hand-written parametric occupancy HMM, MLE fit |
| Writes to | `reports/ghost/` | `data/gold/ghost` |
| Consumed by | the committed report and all documented numbers | **the dashboard** (`backend/api/ghost.py`) |

**Every committed number comes from one implementation; the dashboard serves the other.** Nothing in the repository compares them or declares which is authoritative. A judge opening the Ghost page may see figures that differ from the report with no explanation available.

Two independent models converging is a genuine strength *if presented deliberately*, and a red flag if discovered by a judge. Resolve before judging: either point the dashboard at `reports/ghost/`, or publish a short comparison table naming the authoritative source.

### `ooty_ml/` is structurally orphaned — **documented**
7,688 lines across 42 files, imported by **nothing** in `backend/`, and with no Makefile target that runs it — only a lint target. The offline-train → export → serve split is legitimate architecture, but undocumented it read as dead code to a newcomer.

*Addressed:* `RULES.md` §3 now describes `ooty_ml/` as the offline training and evaluation pipeline and says explicitly that the backend does not import it. The code is unchanged — this was a documentation gap, not a defect.

### Documented layout had drifted — **FIXED**
`RULES.md` §3 listed five directories under `backend/`; ten exist. Undocumented were `backend/ooty_audio/`, `backend/ooty_photo/`, `backend/ooty_ghost/`, and the root-level `ooty_ml/`, `config/`, `reports/`, `tests/`.

*Fix:* §3 now lists all of them with owners, plus the new `requirements.txt`, `Dockerfile` and `.dockerignore`, and carries a short note naming which Ghost implementation produces which artifact.

---

## 9. Gaps

Closed in this branch:

- ~~**No CI.**~~ Added `.github/workflows/ci.yml` — two jobs (`python`: ruff + both suites with `ffmpeg` installed; `web`: `pnpm verify`), pinned to Python 3.12 with pip and pnpm caching. The README already claimed CI ran at that exact path, so this also makes the README true.
- ~~**README has no setup section.**~~ Added a Quickstart: Python version and *why*, venv, both lockfiles, the `ffmpeg` binary, fixtures-mode run needing no data, the real-data path, Docker, and the offline default.
- ~~**README's doc index is incomplete.**~~ It omitted `docs/research.md` (849 lines, referenced by RULES §2), `docs/dataExtraction/`, both agent-doc trees and both `REQUESTS.md` files. Reorganised into Start here / Building / Data and models / Research and review. Every link verified to resolve.
- ~~**Nothing warns about missing `ffmpeg`.**~~ Added to the demo checklist next to the Chromium check.

- ~~**Frontend has no route or component tests.**~~ Added `src/app/routes.test.tsx` — **18 → 34 tests**, covering all 15 routes. The route table moved out of `main.tsx` into `src/app/routes.tsx`, which both the app and the tests import, so a new route cannot be added without being covered. Each route is mounted in a memory router against the existing MSW handlers and asserted to render real content with no error panel. Notes on the harness are in §11.

Still open — none of these are code defects, but each costs marks if a judge finds it first.
- ~~**RULES §1.7 ("simulated" labelled everywhere) is unconfirmed.**~~ Resolved, and the answer is better than the rule anticipated: **the real pipeline never fabricates audio–image pairs.** It groups modalities by site-time event (`ev_<site_id>_<timestamp>` in `ooty_models/export.py:419`) and carries a `co_occurrence_hint` boolean — exactly the "honest framing" the PS2 analysis recommended, since the organiser data is not paired per animal. Nothing simulated reaches the UI, which is why `simulated` appears nowhere in `frontend/web/src` and why the data contract has no field for it. The only synthetic content is `ooty_models_stub`, the development fixture generator, and mock mode already shows a permanent "MOCK DATA" ribbon (`Shell.tsx:74`, which `frontendDocs/agent-rules.md` §12 forbids removing). **§1.7's clause about simulated pairs is moot — there is nothing to label.** Worth saying on the slides as a deliberate choice rather than leaving a judge to wonder.
- **Threshold tuning is reported slightly optimistically.** τ and the occupancy decision threshold are argmax-tuned on the same out-of-fold data they are then reported against. Within the pinned environment this is perfectly reproducible, so it is a *reporting* nuance rather than a bug — but `reports/ghost/report.md` opens with *"All CAL numbers are out-of-fold over held-out sites,"* which is true for **fitting** and not for **selection and thresholding**. `f1@0.5` (0.7016) is the unbiased figure; `best_f1` (0.7059) carries mild winner's-curse bias. One clarifying sentence in the report removes the objection.
- **No `ffmpeg` check** in `make doctor` / `make health`, though the audio path depends on it and its absence is the only thing still failing the suite.
- ~~**The Docker image has not been build-tested.**~~ Both targets now built and run — see §12. This is where **D10** was found.

Closed since the first pass:

- ~~`progress.md` does not exist~~ — created at the repo root (git-ignored and local-only, per RULES §0.1).

---

## 10. Recommended next steps

### Done in this branch
D1–D6 and D8 are fixed; see §5 for each diagnosis and its fix. Packaging was added at the same time:

- **`requirements.txt`** — the direct dependencies only, grouped by purpose, every version checked against the lock. Documents the Python 3.12/3.13 cap and its cause, and that `ffmpeg` is a *binary* rather than a pip package.
- **`Dockerfile`** — two targets. `runtime` builds the dashboard, installs the lock in a venv, and serves the API from a slim image with `ffmpeg`, a non-root user, a healthcheck and a single worker (RULES §7.5). `ghost` installs only numpy/pandas/scipy/scikit-learn, which makes the D5 offline claim structurally true rather than merely asserted.
- **`.dockerignore`** — keeps secrets, `data/`, `models/` and `hackathon_data/` out of the build context.
- **`Makefile`** — `export PYTHONUTF8 := 1`. There are ~100 `read_text`/`write_text` calls with no explicit `encoding=`; rather than edit all of them, UTF-8 mode makes every platform behave the way Linux already did. This is the general form of D2.

### Next — the item that actually moves the score
Reconcile the two Ghost implementations (§8). Either repoint the dashboard or publish the comparison and name the authoritative source.

### Presentation
Lead with the **misleading-trend correction**, quoting the **served** model (RULES §7.8): on the trends it flags as misleading, error drops from **0.2167 to 0.0561** — a 3.9× improvement — and **11 of 11** clear changes are called in the right direction, with 93.3% of truths inside the 90% interval. That is the mission directive, *"discover what is truly disappearing, not merely what is no longer being detected,"* demonstrated with held-out numbers.

Mention that a second, independent implementation (the research stack, different model family) put the BLIND loss count at 130 against the served model's 131. Convergence between two unrelated methods is strong evidence and costs one sentence.

**Do not quote `reports/ghost/` figures on slides or the Trust page** — §7.8 reserves those for research. The accuracy 0.8992 / AUC 0.9607 numbers verified in §7 are research-stack values.

### Where *not* to spend time
Further model-accuracy work. Four of the seven official evaluation criteria are not about classification accuracy, and the weakest verifiable dimension of this project is presentation integrity — two sources of truth, unlabelled simulated data — not modelling quality.

---

## Appendix — reproducing this audit

```bash
# 1. Install the lock FIRST. Auditing without it produces false findings (§6).
#    Requires Python 3.12 or 3.13 — the lock does not resolve on 3.14 (D6).
python -m pip install -r requirements.lock

# 2. Python suites. PYTHONUTF8=1 matters on Windows; the Makefile now exports it.
export PYTHONPATH="$PWD/backend" PYTHONUTF8=1
python -m pytest tests -q                                     # expect 55 passed
python -m pytest -c backend/pyproject.toml backend/tests -q   # expect 167 passed;
                                                              # 4 fail without the ffmpeg binary

# 3. Lint
python -m ruff check backend ooty_ml tests
python -m ruff format --check backend

# 4. Frontend
cd frontend/web && pnpm install --frozen-lockfile && pnpm verify

# 5. Independent Ghost reproduction (~6 min; writes outside the repo, compare to reports/ghost/)
python -c "import sys; sys.path.insert(0,'.'); \
from ooty_ml.ghost.run import run_ghost; \
run_ghost('<organiser-data-dir>', '/tmp/ghost_verify', folds=5, seed=0, budget=30, min_per_region=2)"

# 6. Docker. NOT yet build-tested -- the daemon was down during this audit.
docker build -t ooty .                       # full platform, serves on :8000
docker build --target ghost -t ooty-ghost .  # bonus mission only, no ML stack
```

Expected from step 5 on the pinned stack, matching `reports/ghost/report.md` exactly:
accuracy 0.8992, AUC 0.9607, log-loss 0.2626, ECE 0.037, τ = 0.4, BLIND `genuine_loss` = 130.
If those differ, the environment does not match the lock — check that before suspecting the code.

The organiser dataset directory is local-only and must not be committed. Per-site outputs
(`field_verification.csv`, `occupancy_probabilities.csv`, `trends.csv`) are organiser-derived
and are excluded from this report and from git by design.

---

## 11. Notes on the route-test harness

Four decisions in `src/test/setup.ts` and `vite.config.ts` that are not obvious, recorded so the
next person does not have to rediscover them.

**New devDependencies.** `jsdom`, `@testing-library/react`, `@testing-library/dom`. RULES §10.6
requires owner sign-off for new dependencies — **FE-1 / FE-2 should confirm these**. They are
dev-only and do not reach the bundle.

**The whole suite runs under jsdom**, not just the route tests. Scoping jsdom to a glob meant the
shared setup file (which imports `@testing-library/react` and touches `window`) had to run in the
node environment too, and broke there. The four pure-logic tests are unaffected by a DOM.

**`msw/node` is not used; a `fetch` stub runs the same handlers instead.** jsdom provides
`AbortController` but no `fetch`, so `Request` comes from Node's undici, which brand-checks the
signal and rejects jsdom's — React Router hits this on every navigation. There is a small Proxy
around `Request` in the setup file that retries without the signal when exactly that mismatch
occurs. Running `src/mocks/handlers.ts` directly from a fetch stub keeps one source of mock data
and avoids adding a second layer patching the same globals.

**Heavy libraries are stubbed at the narrowest boundary.** Only `Backdrop` and `AnimalStage` enter
three.js, so those two React components are mocked rather than `three` itself; ECharts and
wavesurfer are stubbed the same way. These are smoke tests — they prove a page mounts and renders
its content, not that pixels are right.

**Two traps that made the tests pass while proving nothing**, both caught and fixed:

1. Without `import '../i18n'` in the setup file, `Shell` throws `i18n.changeLanguage is not a
   function` on mount and *every* page renders the error boundary. The tests were green against a
   fallback.
2. The fetch stub originally resolved relative handler paths against `http://localhost`, but jsdom's
   origin is `http://localhost:3000`, so no handler matched and pages quietly rendered empty.

The assertion that catches both is `queryByRole('alert')` — `PanelError`, which the error boundary
and any failed query fall back to, renders `role="alert"`. Keep that assertion.

One pre-existing warning is expected and harmless: *"Matched leaf route at location /overview does
not have an element or Component"* — `/overview` is a redirect-only route.

---

## 12. Docker: built and run

Both targets built and exercised on Docker 29.4.3 (Linux containers). This is where **D10** was found — the Dockerfile read correctly and produced the wrong image.

| Target | Size | Build | Result |
|---|---|---|---|
| `ghost` | **657 MB** | 1m43s | runs the full bonus-mission pipeline |
| `runtime` (default) | **15 GB** | ~12 min | serves the API and dashboard |

### `ghost`

`python -m ooty_ml ghost` runs in a container with **no torch and no cleanlab installed at all** — the D5 fix proven structurally rather than asserted. Against the organiser CSVs it reproduces the committed report **bit-exactly**: accuracy 0.8992, AUC 0.9607, log-loss 0.2626, Brier 0.0773, ECE 0.037, τ = 0.4, f1@0.5 0.7016. Budget 30.0 across 20 sites, every region ≥ 2.

### `runtime`

Starts with no data or weights mounted and becomes healthy in ~75 s.

```
/api/health   {"ok":true,"mode":"live","store":"fixtures","models_ready":true,
               "models":"stub","gold_version":"fixtures-2026-600","ml_export":"ok",
               "contract_version":"1.0.0"}
GET /                        200   <title>Shola Discovery Studio</title>
GET /api/overview            200
GET /api/observations        200
GET /api/metrics             200
GET /api/data-health         200
GET /api/ghost               404   (expected: no Ghost results in the image, see below)
```

Also confirmed inside the container: runs as non-root (`uid=10001 ooty`), `OOTY_OFFLINE=1`, `PYTHONUTF8=1`, `HF_HOME=/app/models/hf`, and the declared `HEALTHCHECK` reports `healthy` with a failing streak of 0.

`/api/ghost` returning 404 is **correct**, not a defect: `data/gold/ghost` is deliberately not baked into the image, and `backend/api/routes/read.py:227` returns a 404 telling you to run `python -m ooty_ghost run`. Mount `data/` to populate it.

### Two things to decide

**15 GB is impractical to distribute.** It is the CUDA 12.8 torch/torchvision/torchaudio wheels; layer export alone took 423 s. Fine for a GPU laptop that builds locally, but it cannot realistically be pushed to a registry or carried on a stick. The Dockerfile already takes `--build-arg REQS=...`; a `requirements-cpu.txt` with plain `torch`/`torchvision`/`torchaudio` instead of the `+cu128` pins would land near 2–3 GB. Worth doing **only if the image needs to travel**.

**The field-verification site set is not unique.** The container chose CENTRAL 4 / NORTH 7 / SOUTH 9; the host chose 3 / 8 / 9. Both are 20 sites at cost exactly 30 with ≥ 2 per region, and every metric is identical. Container libraries match the host pins exactly (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0); only Python differs (3.12.16 vs 3.14.5). So these are **alternate optima** — the MILP has ties. Not a defect, but if a judge asks "why these sites?", the honest answer is "one of several equally optimal sets", not "the uniquely best one".

---

## 13. Cross-language fusion parity (the last untested scored rule)

RULES §2 says the bucket rules are *"implemented twice, because the browser re-implements them"* — once in `backend/ooty_models_stub/fusion.py` and once in `frontend/web/src/lib/fusion.ts`. Nothing checked that the two agreed. `fusion.test.ts` tested the TypeScript against itself, which cannot catch divergence.

This matters more than ordinary coverage: RULES §1.1 (*"the bucket comes first, never force a species name"*) is the most heavily scored requirement, and §7.7 says no component may bypass the bucket rules. If the two implementations disagree, **the dashboard shows a different bucket than the backend computed** — silently, and on exactly the ambiguous observations a demo leans on.

`frontendDocs/05` §8 had already specified the fix — *"20 cases exported by the backend's Python fusion"* — and it had never been built.

### What was built

| Piece | Role |
|---|---|
| `backend/ooty_models_stub/parity.py` | generates the cases; `python -m ooty_models_stub parity` |
| `frontend/web/src/mocks/fixtures/fusion-cases.json` | 22 cases, inputs + expected bucket/reason/conflict/u |
| `backend/tests/contract/test_fusion_parity.py` | fails if the JSON drifts from the Python |
| `frontend/web/src/lib/fusion.parity.test.ts` | fails if the TypeScript drifts from the JSON |

Change either implementation and one side fails. Expected values are **generated, never hand-written** — a hand-written expectation only encodes what someone believed at the time. Coverage is asserted too: a test fails if any of the seven rows of §6 has no case producing it. Verified the backend half actually catches drift by perturbing a threshold and confirming it fails.

### Two divergences found, resolving differently

**Fixed — `fusion.ts` built the class space from every modality, including absent ones.** Doc §3 says a modality with `w_m = 0` *"changes nothing when combined"*, but an absent modality's unique species key still raised `K`, and `u / K` shifts every class probability. On a near-tied pair it moved `u` by **0.026** and could flip `low_margin`. `fusion.ts` now filters to present modalities, matching the Python.

**Not fixed — a genuine specification ambiguity, referred to C.** On an input that is *both* totally conflicted and noisy, Python returns `ambiguous/conflict` and TypeScript returns `noise/noise`. Doc §4 states the guard as *"if `1 − C < 1e-6`, set bucket `ambiguous`"* (an immediate override); doc §6 lists the rules in order with noise at 2 and conflict at 4. Both readings are defensible, the rules are C's to own, and doc 05 must change first — so neither side was touched. The case is marked `divergence` in the fixture and **asserted both ways**, so the suites stay green and the difference cannot be quietly lost. Both items are filed in `REQUESTS.md`.

### Suites after this work

`backend/tests` **178 passed**, `tests/` **55 passed**, frontend **58 passed** (18 at the start of the audit), ruff clean, 160 files formatted.

**One unresolved observation:** a single run showed 2 backend failures, including `backend/tests/ghost/test_decisions.py::test_works_without_reference_answers`. They did not reproduce in 3 isolated runs or 2 subsequent full runs. Possible ordering or timing flakiness; **not explained**, and recorded here rather than dismissed.

# 03 — ML boundary (the contract between backend and the ML owner)

**Both the backend owner and the ML owner sign this at H1.** Changes after that follow § 7. The backend never imports anything from `ooty_models` except what is listed in § 3, and never reads ML files except those in § 2.

## 1. Principles
- **Files for batch results, functions for interactive work.** Everything the dashboard shows for the archive comes from exported files. Functions are called only for live work (analyze, robustness, Discovery Loop, retrain).
- **The ML side reads silver, the backend reads ML exports.** Neither writes the other's folders.
- **Fusion and bucket rules are the ML side's** (owner C, rules in `../../frontend/frontendDocs/05-fusion-and-buckets.md`). The backend passes their outputs through unchanged.
- **The stub comes first.** `ooty_models_stub` implements this whole contract with fake but valid outputs, so backend and frontend never wait.

## 2. Files the ML side exports (`data/gold/ml/`)
Written by `python -m ooty_models export` (TRAINING_STEPS T17). Atomic writes. Every file listed in `registry.json`.

| File | Grain | Required columns / content |
|---|---|---|
| `registry.json` | — | `contract_version, export_id, created_at, git_commit, git_dirty (tracked files differed from the commit; null outside git), split_hash, seed, models: {name: revision}, thresholds: Thresholds, lambda, files: {name: sha256}` |
| `emb/audio_perch.f16.npy` + `emb/audio_perch.index.parquet` | window | float16 `[N, 1536]`; index: `row, media_id, t0, t1, obs_id` |
| `emb/image_bioclip.f16.npy` + `emb/image_bioclip.index.parquet` | crop | float16 `[M, 768]`; index: `row, media_id, box_id, obs_id` |
| `emb/audio_clap.f16.npy` + index | 10 s window | Optional (taxonomy head) |
| `results.parquet` | observation | See § 2.1 |
| `boxes.parquet` | box | `media_id, box_id, x, y, w, h (pixels), label ('animal'|'person'|'vehicle'), score` — person/vehicle boxes are kept for filtering, **never shown** |
| `regions.parquet` | audio region | `obs_id, t0, t1, f0, f1, label, score` |
| `masks/` | per demo obs | `<obs_id>.npz` with a time-frequency mask on the STFT grid (`n_fft=1024, hop=320` at 32 kHz) — backend inverts it to playable audio (`05` § 3.4) |
| `heatmaps/` | per image obs | `<obs_id>.png` single-channel 0–255, same size as the frame (optional) |
| `clusters.parquet` | cluster | `cluster_id, obs_ids (list), size, bio_purity, artefact_p, taxonomy_json, novelty_mean, cross_modal_support` |
| `map.parquet` | point | `obs_id, x, y` (2-D UMAP) + `anchors.json` (`species_key, x, y`) |
| `soundscape_detections.parquet` | detection | `soundscape_media_id, t0, t1, f0, f1, species_key, bucket, p, obs_id` |
| `references.parquet` | (obs, ref) | `obs_id, kind, ref_media_id, species_key, similarity` (3 per observation) |
| `metrics.json` | — | Shape `Metrics` in `../../frontend/frontendDocs/04` (including `item_scores`) |
| `label_issues.parquet` | media | `media_id, given, suggested, confidence` (cleanlab, optional — feeds Data Health) |
| `explanations/` | — | Not ML: written by D's Adaption job (`../../docs/dataExtraction/sources/D8`), `<obs_id>.json` `{en, ta, evidence, source}` |

### 2.1 `results.parquet` columns (one row per observation)
| Column | Type | Meaning |
|---|---|---|
| obs_id | str | `obs_` + 6 digits, stable across exports (derived from sorted media_ids, see § 2.2) |
| media_ids | list[str] | Audio window media and/or image sequence media in this observation |
| event_id | str | From silver `events.parquet` |
| audio_opinion, image_opinion, tabular_opinion | JSON (nullable) | Exactly `ModalityOpinion` (present, quality, energy_norm, weight, evidence, novelty, p_noise, top (species keys + p), prediction_set) |
| bucket | str | `known` \| `unfamiliar` \| `ambiguous` \| `noise` |
| reason | str | `Fusion.reason` values |
| fused_top | JSON | `[{species_key, p}]` top-3 calibrated |
| prediction_set | list[str] | Conformal set (nullable) |
| conflict, uncertainty, novelty | float | Fusion outputs |
| closest_known_key, closest_known_similarity | str, float | For unfamiliar items |
| would_resolve | list[str] | For ambiguous items |
| co_occurrence_hint | bool | — |
| taxonomy_json | JSON | `TaxonomyPlacement` (nullable) |
| cluster_id | str | Nullable |
| novelty_rank, cross_modal_support | float | Priority inputs from ML (0–1) |
| noise_class | str (optional, **proposed: needs ML sign-off**, see `REQUESTS.md`) | Noise rows only: `rain` \| `wind` \| `chainsaw` \| `engine` \| `other`. `chainsaw`/`engine` become Ecosystem Pulse human-noise alerts. Absent ⇒ no alerts |

`clusters.parquet` may also carry an optional `modality` (`audio` \| `image`, same sign-off). Absent ⇒ the backend infers it from member presence (image if no member has audio, else the more common modality); used only by candidate taxa.

The backend adds: site, coordinates, elevation, ecology, IUCN, recurrence, priority score, media URLs, explanation, review status.

### 2.2 Stable IDs
`obs_id = "obs_" + first 6 digits of int(sha1("|".join(sorted(media_ids))), 16) % 10^6`, with collisions resolved by appending `_2`, `_3`. Same inputs ⇒ same ID across re-exports, so inbox state in SQLite survives a re-run.

### 2.3 Validation on load (backend, `ooty_data gold` and API startup)
1. `registry.json` exists and every file's sha256 matches.
2. `split_hash` equals the frozen split hash in the run record (else: refuse, "ML export was built on different splits").
3. Each result row passes `backend/ooty_data/gold/validate.py::check_result_row` (required columns, probabilities and weights in [0, 1], buckets in the enum, `noise_class` in its enum). Plain Python checks; pandera is not used (not in the lock file). The same function checks live `analyze` and `perturb_and_score` rows in the contract test.
4. Every `obs_id` in `clusters`, `map`, `regions`, `references` exists in `results`.
5. Embedding row counts equal index row counts.
Failure ⇒ `gold` build stops with a precise message; the API keeps serving the previous gold export and `/api/health` reports `ml_export: "rejected: <reason>"`.

## 3. Functions the backend calls (`ooty_models` public interface)
Only these. Called **only from the GPU worker thread** (`06`), never from request handlers.

```python
from dataclasses import dataclass
from typing import Iterator, Literal, Protocol

Stage = Literal["received", "quality", "noise_gate", "embeddings", "open_set",
                "fusion", "ecology", "taxonomy", "explanation", "done"]

@dataclass
class StageEvent:                 # yielded while working; becomes an AnalyzeEvent
    stage: Stage
    status: Literal["started", "done", "error"]
    ms: int | None = None
    detail: str | None = None

@dataclass
class ObservationResult:          # same fields as one results.parquet row (2.1), as Python objects
    obs_id: str
    row: dict

@dataclass
class Perturbation:               # Robustness Lab
    snr_db: float | None = None   # add ESC-50 rain/wind noise at this SNR
    noise_kind: Literal["rain", "wind"] = "rain"
    blur_sigma: float | None = None
    drop: tuple[str, ...] = ()    # modalities to drop: "audio", "image", "tabular"
    remove_location: bool = False

@dataclass
class Probe:                      # Discovery Loop
    probe_id: str
    name: str
    positives: list[str]          # obs_ids
    negatives: list[str]
    threshold: float
    val_auc: float | None

@dataclass
class Detection:
    obs_id: str
    score: float

class Models(Protocol):
    def load(self, models_dir: str, gold_ml_dir: str, device: str = "cuda") -> None: ...
    def ready(self) -> dict: ...                       # {"ok": bool, "vram_mb": int, "models": {...}}
    def analyze(self, path: str, meta: dict) -> Iterator[StageEvent | ObservationResult]: ...
    def perturb_and_score(self, obs_id: str, p: Perturbation) -> ObservationResult: ...
    def discovery_train(self, name: str, positives: list[str], negatives: list[str]) -> Probe: ...
    def discovery_scan(self, probe: Probe, limit: int = 500) -> list[Detection]: ...
    def discovery_register(self, probe: Probe) -> str: ...      # returns new species_key
    def retrain_heads(self, labels: list[dict]) -> dict: ...     # labels: {obs_id, action, species_key?}; returns metric deltas
```

| Function | Called by | Time budget (RTX 5050) | Must | Must not |
|---|---|---|---|---|
| `load` | API startup | ≤ 60 s | Load all models fp16, warm with one dummy input | Download anything (weights are pre-fetched in E10) |
| `analyze` | `POST /api/analyze` job | ≤ 30 s for a 30 s clip or one image | Yield every stage in order; end with exactly one `ObservationResult`; raise `ModelError(user_message)` on bad input | Write files outside `meta["work_dir"]` |
| `perturb_and_score` | Robustness Lab | ≤ 5 s | Work from cached media/embeddings where possible | Mutate stored results |
| `discovery_train` | Discovery Loop | ≤ 10 s | Logistic probe on cached embeddings | Touch test-unknown species |
| `discovery_scan` | Discovery Loop | ≤ 10 s for the full archive | Return detections sorted by score | — |
| `discovery_register` | Discovery Loop | ≤ 2 s | Add the prototype so later `analyze` calls treat it as known | Rewrite `results.parquet` |
| `retrain_heads` | Feedback loop (P2) | ≤ 60 s | Return `{metric: (before, after)}` | Block other jobs longer than its budget |

**`meta` passed to `analyze`** (built by `backend/api/job_handlers.py`; the contract checker builds the same dict):

| Key | Always | Meaning |
|---|---|---|
| `obs_id`, `media_id` | ✓ | IDs the result must use (`obs_live_N`, `aud_upHEX` / `img_upHEX`) |
| `modality` | ✓ | `audio` \| `image` (from magic bytes, not the file name) |
| `original_name` | ✓ | The uploaded file name (the stub's name rules read it) |
| `work_dir` | ✓ | The only folder the models may write to |
| `quality` | ✓ | Backend signal quality: audio `{snr_db, clipping, rain_energy, wind_energy, flatness, q_audio}`, image `{blur, brightness, ir, coverage, q_image}` |
| `duration_s` | audio | Seconds after decoding at 32 kHz |
| `width`, `height` | image | Pixels |

Location, site and time are **not** passed: ecology is computed by the backend after the result.

Errors: the ML side raises `ooty_models.ModelError(message)` for user-facing problems (corrupt file, wrong sample rate after resampling…) and lets anything else propagate; the worker turns both into `status: "error"` events (`06`).

GPU: the ML side keeps peak VRAM < 7 GB, uses `torch.inference_mode()`, and frees per-call tensors. The backend guarantees **one call at a time**. The 7 GB budget assumes the 8 GB demo laptop; on a smaller card it is not achievable — `make doctor` reports total VRAM and warns below the budget.

## 4. The stub (`backend/ooty_models_stub/`, card `specs/ml-stub.md`)
- Implements every function in § 3 with **deterministic** outputs seeded from the input (path hash / obs_id), valid against the schemas.
- `analyze` sleeps ~150 ms per stage so the UI's stage timeline is realistic; files whose name contains `rain` come back as `noise`, `unknown` as `unfamiliar`, `blurry` as `ambiguous/low_quality`.
- `export` writes a full `data/gold/ml/` from the fixture generator (`../../frontend/frontendDocs/specs/fixtures.md`), so `ooty_data gold` and the API can run end to end before any model exists.
- Switched by `OOTY_MODELS=stub|real` (default `stub` until the ML owner says the real package is ready).
- **Rehearsal export** (`python -m ooty_models_stub rehearse --data data`, `backend/ooty_models_stub/rehearse.py`): writes `data/gold/ml/` in this contract's format for the **real silver media** A downloaded, so silver → gold → API → dashboard is rehearsed on real files before the models exist. It is not a model: buckets come from labels (trained species → Known, labelled but untrained → Unfamiliar, noise role → Noise, unlabelled → hard case), then pass through the stub's fusion rules. Observations pair audio with image sequences inside each silver event. `registry.json` says `rehearsal-stub (labels, not a model)`. Training media are left out unless `--include-train`. Its `metrics.json` is **computed** from the export against its labels (it measures the label-stub, so expect near-perfect scores; never quote them): no near/far split, so both AUROCs are the same; empty robustness and ablation lists.
- In gold mode the stub also loads the gold export's `results.parquet`, `map.parquet` and silver audio SNR, so the Robustness Lab and the Discovery Loop work on rehearsal or organiser gold.

## 5. Contract test (both sides run it)
`backend/tests/contract/test_ml_boundary.py`, parametrised over `[stub, real]` (real skipped if not installed):
1. `load` then `ready()["ok"]`.
2. `analyze` on 3 fixture files (clip, image, rain): stages in order, one result, result row valid against `results` schema.
3. `perturb_and_score` with each perturbation field; `drop=("image",)` gives `image_opinion.present == False`.
4. `discovery_train` → `discovery_scan` → `discovery_register` round trip.
5. Export validation (§ 2.3) passes on a fresh export.
Also checked: the § 3 signatures and dataclasses exist; an empty file raises `ModelError`; nothing is written outside `meta["work_dir"]`; each call stays inside its time budget (§ 3 table).

The checks live in `backend/ooty_models_stub/contract.py`, so the ML owner runs exactly the same thing on their package:
```
python -m ooty_models_stub check --real --gold-ml data/gold/ml      # real ooty_models (GPU)
python -m ooty_models_stub check --device cpu                       # the stub
```
The ML owner runs it before every export they hand over; the backend runs it in CI and at every checkpoint.

## 6. Hand-over moments
| When | ML delivers | Backend does |
|---|---|---|
| H1 | Signs this doc; `ooty_models` skeleton with the § 3 signatures | Stub + contract test in place |
| H10 | First real `gold/ml/` export (results, boxes, regions, references) | `ooty_data gold`; dashboard switches from fixtures to gold |
| H14 | Clusters, map, soundscape detections, priorities' ML inputs | Rebuild gold |
| H16 | `analyze`, `perturb_and_score`, discovery functions working on the GPU | Switch `OOTY_MODELS=real`; live paths tested |
| 12:00 + 2 h | Re-export on organiser data | Rebuild gold; intake card done |

## 7. Changing the contract
1. Write the change here first (diff in the PR description), agreed by both owners.
2. Bump `registry.json → contract_version` (minor: added optional field; major: renamed/removed/retyped).
3. Update the stub, the pandera schemas and the contract test in the same change.
4. If it changes an API response, update `backend/api/schemas.py` and `../../frontend/frontendDocs/04-data-contract.md`, then tell FE-2.

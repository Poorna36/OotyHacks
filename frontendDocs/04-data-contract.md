# 04 — Data contract (owner: FE-2; agreed with A/B/C at H0)

The single source of truth is `api/schemas.py` (Pydantic v2). FastAPI publishes it as OpenAPI; `pnpm gen:types` turns that into `web/src/lib/api-types.ts`, and `web/src/lib/schemas.ts` (zod) checks responses in dev mode. The TypeScript below is the **agreed shape**; field names are final once agreed at H0 and change only through FE-2.

## 1. Conventions
- IDs: `obs_000123`, `clu_007`, `site_S03`, `sc_000045` (soundscape), `job_<uuid>`.
- Times: ISO 8601 with offset, local IST (`2026-12-20T05:42:10+05:30`).
- Probabilities and scores: floats in [0, 1], **calibrated** where named `p`. Priority score: 0–100.
- Species: `{ key: string; common: string; scientific: string; gbif_key?: number }` — `key` is our slug of the GBIF accepted name (`sambar`, `asian_common_toad`, `bengal_monitor`).
- Lists are paginated with a cursor: `{ items: T[]; next_cursor: string | null; total: number }`.
- Errors: HTTP 4xx/5xx with `{ error: { code: string; message: string } }`.
- Media URLs are relative (`/media/...`); the frontend never builds media paths itself.

## 2. Core types
```ts
type Bucket = 'known' | 'unfamiliar' | 'ambiguous' | 'noise';
type Modality = 'audio' | 'image' | 'tabular';           // tabular = organiser acoustic-feature table, if provided
type Band = 'high' | 'medium' | 'low';

interface Species { key: string; common: string; scientific: string; gbif_key?: number; iucn?: 'CR'|'EN'|'VU'|'NT'|'LC'|'DD'|'NE' }
interface SpeciesScore { species: Species; p: number }    // calibrated

interface ModalityOpinion {            // per-modality model output, used by fusion (see 05)
  present: boolean;
  quality: number;                     // q_m in [0,1]: blur/brightness for image, SNR-based for audio
  energy_norm: number;                 // Ũ_m in [0,1], normalised energy uncertainty (QMF)
  weight: number;                      // w_m = clip(q_m·(1−λ·Ũ_m), 0, 1), precomputed by backend
  evidence: Record<string, number>;    // Dirichlet evidence per species key (>= 0), union class space
  novelty: number;                     // open-set score in [0,1] (higher = less like any known species)
  p_noise: number;                     // noise-gate probability (audio) or empty-frame probability (image)
  top: SpeciesScore[];                 // top-3 calibrated
  prediction_set?: string[];           // conformal set (species keys), if available
}

interface AudioEvidence extends ModalityOpinion {
  clip_url: string; isolated_url?: string; spectrogram_url: string; attribution_url?: string;
  spec_meta: SpecMeta; duration_s: number; sample_rate: number; snr_db: number;
  rain_energy: number; wind_energy: number;                       // 0–1
  regions: { t0: number; t1: number; f0: number; f1: number; label: string; score: number }[];
}
interface SpecMeta { px_per_s: number; height_px: number; f_min: number; f_max: number; scale: 'mel_htk'; colormap: 'magma' }

interface ImageEvidence extends ModalityOpinion {
  url: string; thumb_url: string; heatmap_url?: string; width: number; height: number;
  boxes: { x: number; y: number; w: number; h: number; label: string; score: number }[];   // pixels, top-left origin
  quality_detail: { blur: number; brightness: number; ir: boolean; occlusion: number };
}

interface Fusion {
  bucket: Bucket;
  reason: 'novel' | 'conflict' | 'low_margin' | 'high_uncertainty' | 'low_quality' | 'noise' | 'confident';
  top: SpeciesScore[];                 // fused, calibrated
  prediction_set?: string[];
  weights: Partial<Record<Modality, number>>;
  conflict: number;                    // Dempster conflict mass C in [0,1]
  uncertainty: number;                 // fused u in [0,1]
  novelty: number;                     // fused novelty
  closest_known?: { species: Species; similarity: number };
  would_resolve?: ('longer_recording' | 'clearer_photo' | 'second_modality')[];
  co_occurrence_hint?: boolean;        // both modalities confident but different species
}

interface Ecology {
  plausibility: number;                // 0–1
  elevation_m: number; species_elev_range_m?: [number, number];
  month_prior?: number;                // 0–1
  nearby_records: number;              // GBIF records of the top species within 5 km
  flags: ('range_anomaly' | 'season_anomaly' | 'never_recorded_here')[];   // flags only, never change the bucket
}

interface TaxonomyPlacement { family: string; family_p: number; genus?: string; genus_p?: number; source: 'animalclap' | 'biolingual' | 'bioclip2'; traits?: Record<string, { value: string; p: number }> }

interface PriorityBreakdown {          // Blueprint v4 formula; components 0–1, score 0–100
  score: number; novelty: number; recurrence: number; ecological_anomaly: number;
  signal_clarity: number; cross_modal_support: number; iucn_weight: number;
}

interface Explanation { en: string; ta?: string; evidence: { kind: 'audio_region'|'image_box'|'record'|'reference'|'metric'; ref: string; label: string }[]; source: 'adaption' | 'template' }

interface Reference { kind: 'audio' | 'image'; species: Species; url: string; thumb_url?: string; similarity: number }

interface Observation {
  id: string; site_id: string; lat: number; lon: number; elevation_m: number; recorded_at: string;
  audio?: AudioEvidence; image?: ImageEvidence; tabular?: ModalityOpinion;
  fusion: Fusion; ecology: Ecology; taxonomy_placement?: TaxonomyPlacement;
  cluster_id?: string; priority?: PriorityBreakdown; explanation: Explanation; references: Reference[];
  review?: { status: InboxStatus; note?: string; by?: string; at?: string };
}
type ObservationSummary = Pick<Observation, 'id'|'site_id'|'recorded_at'|'elevation_m'> & {
  bucket: Bucket; headline_species?: Species; p?: number; band?: Band;
  modalities: Partial<Record<Modality, { present: boolean; weight: number }>>;
  conflict: number; thumb_url?: string; mini_spec_url?: string; priority?: number;
};

interface Cluster {
  id: string; size: number; sites: string[]; nights: number; recurrence: number[];   // detections per night
  bio_purity: number; artefact_p: number; centroid: [number, number];
  taxonomy_placement?: TaxonomyPlacement; exemplars: ObservationSummary[];
  hour_histogram: number[];            // 24 values
  priority: PriorityBreakdown; status: InboxStatus;
}

type InboxStatus = 'new' | 'investigating' | 'confirmed_known' | 'candidate_new' | 'artefact';
interface InboxItem { id: string; kind: 'observation' | 'cluster'; ref_id: string; rank: number; priority: PriorityBreakdown; status: InboxStatus; note?: string; title: string; thumb_url?: string; why: string }

interface MapPoints {                  // columnar for speed (20k points ≈ 1 MB)
  id: string[]; x: number[]; y: number[]; bucket: Bucket[]; cluster: (string | null)[];
  site: string[]; hour: number[];
  anchors: { species: Species; x: number; y: number }[];   // known-species centroids
}

interface Soundscape { id: string; site_id: string; start: string; duration_s: number;
  tiles: { t0: number; t1: number; url: string }[]; spec_meta: SpecMeta; clip_url: string;
  detections: { t0: number; t1: number; f0?: number; f1?: number; species?: Species; bucket: Bucket; p: number; obs_id?: string }[] }
```

Overview, Trends, DataHealth and Metrics:
```ts
interface Overview { processed: number; by_bucket: Record<Modality, Record<Bucket, number>>; new_clusters: number;
  top_priorities: InboxItem[]; data_health_score: number; sites: { id: string; name: string; lat: number; lon: number; elevation_m: number; count: number }[];
  intake?: { status: 'waiting' | 'running' | 'done' | 'failed'; stage?: string; started_at?: string } }
interface Trends { richness_by_elev_month: { elev_band: string; month: number; species: number }[];
  activity_by_hour: { hour: number; count: number; bucket: Bucket }[];
  richness_by_elev: { elev_m: number; species: number }[];
  weather_vs_detection: { rain: number; wind: number; detections: number; site_id: string; date: string }[];
  anomalies: ObservationSummary[]; iucn: Record<string, number> }
interface DataHealth { sources: { id: string; name: string; files: number; rows?: number; missing_pct: number; duplicates_removed: number;
  name_flags: number; label_issues: number; quarantined: number; licence: string; status: 'good'|'warning'|'serious'|'critical' }[];
  name_flags: { source_name: string; matched: string; match_type: string; note: string }[];
  adaption_quality?: { before: number; after: number; metric: string }; intake_stages?: { stage: string; status: string; seconds?: number }[] }
interface Metrics {
  known: { macro_f1: number; top1: number; cmap?: number };
  open_set: { auroc_near: number; auroc_far: number; fpr95: number; oscr?: number; open_f1: number; false_known_rate: number };
  discovery: { gcd_acc_all: number; gcd_acc_old: number; gcd_acc_new: number; ami: number };
  calibration: { ece: number; reliability: { bin: number; conf: number; acc: number; n: number }[] };
  robustness: { snr_db: number; open_f1: number; known_f1: number }[];
  ablations: { name: string; variant: string; metric: string; value: number }[];
  thresholds: Thresholds; lambda: number;
  item_scores: { id: string; novelty: number; is_unknown: boolean; is_noise: boolean; p_noise: number; true_bucket?: Bucket }[]; // test set, for the threshold slider
}
interface Thresholds { tau_noise: number; tau_novel: number; tau_conflict: number; tau_uncertainty: number; tau_margin: number }
```

Live analysis events (SSE):
```ts
type Stage = 'received'|'quality'|'noise_gate'|'embeddings'|'open_set'|'fusion'|'ecology'|'taxonomy'|'explanation'|'done';
interface AnalyzeEvent { job: string; stage: Stage; status: 'started' | 'done' | 'error'; ms?: number; detail?: string; observation_id?: string }
```
Wire format: `event: stage\ndata: {AnalyzeEvent JSON}\n\n`; the final event has `stage: 'done'` and `observation_id`. On failure: `status: 'error'` with `detail` (human-readable), then the stream closes.

## 3. Endpoints
| Method & path | Returns | Notes |
|---|---|---|
| `GET /api/health` | `{ ok, mode: 'live'|'snapshot', models_ready }` | Used by the shell status pill |
| `GET /api/overview` | `Overview` | |
| `GET /api/observations` | `Page<ObservationSummary>` | Query: `bucket` (multi), `modality`, `site`, `from`, `to`, `conf_min`, `missing` (modality), `conflict` (bool), `q` (species text), `sort` (`time`\|`priority`\|`confidence`), `cursor`, `limit` (≤ 200) |
| `GET /api/observations/{id}` | `Observation` | |
| `GET /api/clusters` | `Cluster[]` | Sorted by priority |
| `GET /api/clusters/{id}` | `Cluster & { members: ObservationSummary[] }` | |
| `GET /api/map` | `MapPoints` | |
| `GET /api/soundscapes` · `/{id}` | `Soundscape[]` · `Soundscape` | |
| `GET /api/inbox` | `InboxItem[]` | |
| `PATCH /api/inbox/{id}` | `InboxItem` | Body `{ status?, note? }` |
| `POST /api/feedback` | `{ accepted: true, retrain_job?: string }` | Body `{ obs_id, action: 'confirm'|'relabel'|'noise', species_key? }` (P2: triggers head retraining) |
| `GET /api/trends` · `/api/data-health` · `/api/metrics` | `Trends` · `DataHealth` · `Metrics` | |
| `POST /api/analyze` | `{ job }` | `multipart/form-data`: `file` (audio ≤ 60 s: wav/ogg/mp3/flac; or image ≤ 10 MB: jpg/png), optional `site_id`, `lat`, `lon`, `recorded_at` |
| `GET /api/analyze/{job}/events` | SSE stream of `AnalyzeEvent` | |
| `GET /media/*` | files | `Cache-Control: max-age=86400` |

## 4. Media rules (so overlays line up)
- **Spectrogram image** for a clip of `duration_s`:
  - width = `round(duration_s · px_per_s)`; height = `height_px`
  - defaults: `px_per_s = 100`, `height_px = 256`, mel scale (HTK formula), `f_min = 50`, `f_max = 16000` (32 kHz audio)
  - colormap magma; WebP ≤ 150 KB
- **Frequency → y pixel:** `mel(f) = 2595·log10(1 + f/700)`; `y = height_px · (1 − (mel(f) − mel(f_min)) / (mel(f_max) − mel(f_min)))`. Time → x: `x = t · px_per_s`. The backend renders with `librosa` `htk=True` to match.
- **Attribution map:** same size as the spectrogram, a transparent PNG/WebP (alpha = importance).
- **Isolated audio:** same length as the clip, Opus or WAV.
- **Soundscape tiles:** 10 s each (1,000 px wide at 100 px/s), so a 4-min soundscape is 24 tiles.
- **Thumbnails:** 320 px on the long side, WebP. Camera frames: max 1600 px on the long side for the evidence board.

## 5. Example (trimmed)
```json
{ "id": "obs_000417", "site_id": "site_S02", "lat": 11.38, "lon": 76.52, "elevation_m": 2290,
  "recorded_at": "2026-12-20T05:42:10+05:30",
  "audio": { "present": true, "quality": 0.82, "energy_norm": 0.71, "weight": 0.49, "novelty": 0.88, "p_noise": 0.06,
    "evidence": { "malwht1": 3.1, "nilfly2": 1.2 }, "top": [ { "species": { "key": "malwht1", "common": "Malabar Whistling-Thrush", "scientific": "Myophonus horsfieldii" }, "p": 0.31 } ],
    "clip_url": "/media/audio/obs_000417.ogg", "spectrogram_url": "/media/spec/obs_000417.webp",
    "spec_meta": { "px_per_s": 100, "height_px": 256, "f_min": 50, "f_max": 16000, "scale": "mel_htk", "colormap": "magma" },
    "duration_s": 5, "sample_rate": 32000, "snr_db": 14.2, "rain_energy": 0.05, "wind_energy": 0.12,
    "regions": [ { "t0": 1.1, "t1": 2.4, "f0": 3200, "f1": 6100, "label": "call", "score": 0.9 } ] },
  "fusion": { "bucket": "unfamiliar", "reason": "novel", "top": [], "weights": { "audio": 0.49 }, "conflict": 0.0,
    "uncertainty": 0.58, "novelty": 0.88,
    "closest_known": { "species": { "key": "common_tree_frog", "common": "Common Tree Frog", "scientific": "Polypedates maculatus" }, "similarity": 0.41 } },
  "ecology": { "plausibility": 0.7, "elevation_m": 2290, "nearby_records": 0, "flags": ["never_recorded_here"] },
  "explanation": { "en": "…", "ta": "…", "evidence": [], "source": "adaption" }, "references": [] }
```
(Mock values; real species keys come from the frozen splits in `data/manifests/plan_*.parquet` — Dataset Plan v5: mammals, reptiles, amphibians, insects.)

## 6. Change process
1. Propose in the team chat (who needs it, why).
2. FE-2 edits `api/schemas.py`, runs `pnpm gen:types`, updates fixtures and `05` if fusion fields change.
3. Every open agent session runs `pnpm typecheck` and fixes its own code.
4. Additive changes (new optional fields) are free; renames or removals need both FE owners and the ML owner to agree.

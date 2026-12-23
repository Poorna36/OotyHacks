# 01 — Frontend plan: "Shola Discovery Studio"

> Ooty Hacks 2026 · Mission 02 — Beyond the Canopy. **Status: approved by the team on 19 Dec 2026.** Details live in the other docs in this folder; this file is the overview.

## Context
The problem statement (§5) requires an interactive dashboard showing:
- species recognition results
- acoustic signals and spectrograms
- camera-trap observations
- unknown biological clusters
- biodiversity trends and ecological correlations
- prediction confidence and investigation priorities

Judges score explainability, uncertainty, multimodal integration and "overall functionality and innovation".

The backend comes from Blueprint v4:
- frozen Perch 2.0 or AnimalCLAP (audio: frogs, mammals, insects) / BioCLIP 2 (images: mammals, reptiles, amphibians)
- 4 open-set buckets
- evidential fusion with QMF weights
- clusters
- taxonomy placement (AnimalCLAP / BioLingual)
- priority score
- Adaption explanations (EN + Tamil)

Decisions made by the user:
- **React + TypeScript**
- **Precomputed data + one live-upload path** on the RTX 5050
- **2 frontend people, both working through AI coding agents**

**Implication of AI agents:** each person can run 2–3 agent sessions in parallel. The bottleneck moves from typing code to:
- clear specs
- a design system set up first, so generated screens look consistent
- a typed data contract
- fast human review
- frequent merges

So this plan:
- **widens the scope:** the earlier "P1/P2" features are now in plan
- **front-loads the foundation** (contract, design system, agent rules)
- **runs screens in parallel waves**
- **makes FE-2 also own the API serving layer,** which takes load off the ML people

**Outcome:** an offline-first app that tells one discovery story in 3 minutes, includes interactive "proof" features no other team will have, and still works if the backend crashes.

## Product principles (also written into the agents' rules file)
1. **The bucket is the headline, never a forced species.** For Unfamiliar or Ambiguous items, species names only appear as "closest known (not a match)", with the similarity and the threshold.
2. **Every claim shows its evidence:** audio region, image box, ecology record, taxonomy, and links to the raw data.
3. **Uncertainty is visible and useful:**
   - calibrated %, a High / Med / Low band, and the conformal prediction set
   - Ambiguous items say *what would resolve them*
4. **Missing data looks intentional** ("No image: weight 0"). This mirrors requirement 4C.
5. **Offline-first:** no CDN; fonts, icons and the map basemap are bundled.

## Stack (versions pinned at scaffold time so agents can't pull mismatched major versions)
| Concern | Choice |
|---|---|
| App | Vite + React 19 + TypeScript (strict), SPA, pnpm |
| UI | Tailwind CSS v4 + shadcn/ui (Radix) + lucide icons |
| Routing / server state | React Router v7 (filters in the URL, so every state is a deep link) · TanStack Query |
| Long lists | TanStack Table + TanStack Virtual |
| Charts + embedding map | Apache ECharts (`large` scatter, polygon brush, heatmaps): one library for everything |
| Audio | wavesurfer.js v7 (waveform, regions, playhead) + precomputed spectrogram image on a canvas with SVG overlays |
| Images | Canvas/SVG boxes + zoom/pan |
| Map | MapLibre GL + local PMTiles extract of the Nilgiris + a DEM hillshade (fallback: static hillshade image) |
| i18n | react-i18next EN + Tamil; Noto Sans Tamil bundled |
| Contract | Pydantic (`api/schemas.py`) → OpenAPI → `openapi-typescript`; zod checks in dev |
| Mocks | MSW (Mock Service Worker) + realistic fixtures (real v5 species: Western Ghats mammals, reptiles, amphibians and insects; Nilgiri sites and elevations) |
| State | Zustand (global audio player, story mode, what-if toggles) |
| Tests | Vitest · Playwright (route screenshots + end-to-end demo path) |
| API serving | FastAPI + DuckDB over the gold Parquet files; SSE (server-sent events) for live analysis; serves the SPA and `/media` |

Bucket and chart colours are already validated: see `03-design-system.md`.

## Ownership (who directs which agents)
| | FE-1 (D): experience & design-system owner | FE-2: data-viz, interaction & API owner |
|---|---|---|
| Owns | Design tokens, `components/ui`, `components/evidence`, shell, i18n, story mode, presentation mode | `api/` serving layer, contract + fixtures, `features/discover`, charts, live analysis, snapshot build |
| Screens | Overview, **Evidence board**, Inbox, Data health, Story | Feed, **Discovery**, Trust, Ecology, Soundscape explorer, Live analysis |
| Also | Runs the Adaption jobs (explanations, Tamil, preference pairs) while agents build UI; fact-checks the explanation text against the data | Makes model outputs available through the API: wraps B/C's inference functions for `/api/analyze` |
| Human-only work | Visual taste review, story script, hero-item choice (with team), pitch | Integration checkpoints, performance and offline tests, merge decisions |

- **Conflict rule:** each agent session writes only inside its feature folder.
  - Shared components change only through FE-1.
  - The contract changes only through FE-2 (`schemas.py` → regenerate types → fixtures).

## AI operating model
- **Agent rules (`web/CLAUDE.md`):**
  - the stack and pinned versions, and the folder rules
  - "use tokens and `components/ui` only, no ad-hoc colours"
  - the bucket-first copy rule; every string through i18n keys; no CDN
  - accessibility rules
  - the verify command: `pnpm typecheck && pnpm lint && pnpm test && pnpm shot <route>`
  - no AI attribution trailers in commits
- **Spec cards (`web/specs/<feature>.md`):** one per screen. Each card covers:
  - the goal and route
  - which fixtures it uses and the components involved
  - every state: loading, empty, error, missing modality
  - interactions and acceptance criteria
  - screenshot targets at 1920×1080 and 1366×768

  The screen specs below become these cards word for word.
- **Parallel sessions:** each session runs in its own git worktree and branch (`git worktree add ../ooty-<feature> feat/<feature>`). Two to three sessions per person.
- **Agents check their own work:** each session must pass the verify command and attach a Playwright screenshot of its route before asking for review.
- **Review loop:** a human reviews the screenshot and diff in ≤ 10 min. Anything off-spec goes back to the agent with one precise instruction.
- **Integration checkpoints** every 2 h (H2, H4, …):
  - merge to `main`
  - `main` must build and pass the end-to-end demo path
  - if a checkpoint fails, everyone fixes `main` before starting new waves
- **AI-specific risks and their guards:**

  | Risk | Guard |
  |---|---|
  | Inconsistent styling | Tokens + lint rules |
  | Agents inventing library APIs | Pinned versions + doc links in the spec cards |
  | Contract drift | Generated types + zod |
  | Over-building | Time box on every spec card |
  | Merge conflicts | Folder ownership |
  | Wrong numbers in the UI | Fixtures cross-checked against the real gold data at H14 |

## Screens and features
| Route / feature | What it does | PS §5 / judging link | Tier | Wave |
|---|---|---|---|---|
| `/` Overview | KPI row (processed, bucket split per modality, new clusters, top priority, data-health score); site map; trends strip (elevation × month heatmap, activity by hour); top-5 priorities; organiser-intake card | trends, priorities | P0 | 1 |
| `/feed` Triage feed | Virtualised list and gallery; bucket-first headlines; modality icons; URL filters (bucket, modality, site, date, confidence, missing, conflict); `j`/`k`/`Enter`/`Space` keys | species results, camera traps | P0 | 1 |
| `/obs/:id` **Evidence board** | Details below | spectrograms, camera traps, confidence, explanation | P0 | 1 |
| `/discover` **Discovery** | Embedding (UMAP) map coloured by cluster/bucket/site/hour; known-species anchors; artefact clusters greyed; hover mini-spectrogram; lasso summary; cluster cards (size, sites × nights, recurrence sparkline, purity, artefact probability, taxonomy, traits); cluster detail with an exemplar grid, "listen to the cluster", hour histogram, site map | unknown clusters | P0 | 1 |
| `/inbox` Scientist inbox | Ranked; score as a stacked bar of the Blueprint components; status workflow; notes; "why this rank"; CSV export | priorities | P0 | 2 |
| Story mode `?story=1` | 9-step spotlight tour from `story/script.json` (step 6, what-if, is optional), ←/→ keys | the demo | P0 | 2 |
| Tamil toggle | EN/தமிழ் for explanations and key labels | Ooty-specific; sponsor | P0 | 2 |
| `/analyze` Live analysis | Drop zone + sample-file buttons; SSE stage timeline (quality → noise gate → embeddings → open-set → fusion → ecology → taxonomy → explanation); opens the evidence board | innovation, functionality | P1 | 2 |
| `/trust` Model & evaluation | Metric tiles; reliability diagram; ROC (near vs far); robustness vs SNR; ablation tables; **live threshold slider** (precomputed scores; buckets and metrics recompute in the browser); leakage caveat | judging criteria as numbers | P1 | 2 |
| `/soundscape/:id` **Soundscape explorer** | Scrub a 4-min soundscape as a tiled spectrogram with multi-label detections stacked over time, so overlapping callers are visible | 4B overlapping signals | P1 | 2 |
| `/data` Data health | Per-source cards (rows, missing %, duplicates, name flags incl. tahr/gaur, label issues, quarantine); Adaption before→after; organiser intake stages | 4A | P1 | 2 |
| `/ecology` Ecology | Richness vs elevation; month × elevation; activity by hour per species/cluster; rain/wind vs detection rate; range anomalies; IUCN | trends, correlations | P1 | 2 |
| **What-if fusion** (evidence board) | Toggle a modality off or degrade its quality. Dempster–Shafer fusion re-runs **in the browser** (TypeScript) from the per-modality evidence: bucket, weights and conflict update instantly | 4C live proof | P2 | 3 |
| **Compare mode** | Unknown vs its closest known side by side: spectrograms + feature deltas (peak frequency, call length, active hours) | XAI counterfactual | P2 | 3 |
| **Feedback loop** | Relabel or confirm → backend retrains the linear heads on cached embeddings in seconds → metrics tile updates | "adapting" story | P2 | 3 |
| Lasso → candidate cluster | Turn a selection into a new inbox item | discovery workflow | P2 | 3 |
| Field report | Print-CSS report of an inbox item or cluster (EN + Tamil) for forest staff | real-world use | P2 | 3 |
| Presentation mode `?present=1` | 18 px base font, large hit areas, developer chrome hidden; light theme (dark optional) | demo legibility | P1 | 3 |

**Cut order if behind:**
1. P2 features, in reverse order of the table
2. `/ecology` (Overview keeps the lite trends)
3. `/data` and `/trust` (their numbers move to slides)

Everything marked P0 is never cut.

### Evidence board (hero screen) detail
**Header:**
- ID, site, time, elevation, bucket badge, priority pill.
- Actions: Confirm · Relabel · Mark noise · Send to inbox · Compare.

**Left (2/3):**
- **Audio panel:**
  - spectrogram with a kHz axis, detection regions and an attribution-overlay toggle; waveform with a synced playhead
  - loop a region, 0.5× speed
  - **Raw ↔ Isolated signal** toggle ("hear what the model heard")
  - SNR, rain and wind badges
- **Image panel:** boxes, zoom, quality badges (blur, IR, occlusion), heatmap toggle.

**Right (1/3):**
1. **Decision card:** the bucket + one-line reason, e.g. "Not forced: closest known 0.41 < threshold 0.62".
2. **Per-modality cards:** top-3 with calibrated bars, the conformal set, and the weight w_m = quality × reliability. A missing modality shows "weight 0".
3. **Conflict meter** in plain language.
4. **Ecology plausibility:** elevation range vs this observation, the month prior, nearby GBIF records, IUCN.
5. **Taxonomy placement + traits.**
6. **Nearest known references:** 3, playable.
7. **Explanation:** EN/தமிழ், cached Adaption text with evidence citations, labelled as Adaption-generated.

Each panel has its own error boundary.

## Design system (FE-1, built first in wave 0)
- **Bucket tokens:** each bucket always shows an icon, a label and a colour (safe for colour-blind viewers).
  - Known: teal, check icon
  - Unfamiliar biological: violet, compass icon
  - Noise: slate, signal-off icon
  - Ambiguous: amber, help icon
- **Palette:** shola-forest neutrals; magma colormap for spectrograms.
- **Type:** Inter for the UI; JetBrains Mono with tabular numerals for IDs and numbers; Noto Sans Tamil.
- **Core components:** `BucketBadge`, `Confidence` (% + band + set chips), `ModalityIcon`, `WeightBar`, `ScoreStack`, `EvidenceLink`, `MissingModality`, skeletons, empty and error states.
- **Component gallery:** a `/dev/gallery` route renders every component with fixtures. Humans review agent output there in seconds.
- **Accessibility:** keyboard paths for the feed, inbox and story; visible focus; contrast AA; Lighthouse accessibility ≥ 90.

## Data contract (FE-2 owns; agreed with the ML owners in wave 0)

> Summary only. The full, final contract is `04-data-contract.md`, and the bucket/fusion rules are `05-fusion-and-buckets.md`; they win if anything here differs.

### Core types
- `Observation` {id, site_id, lat, lon, elevation_m, recorded_at, audio?, image?, fusion, ecology, taxonomy_placement?, cluster_id?, priority?, explanation, references[]}
- `AudioEvidence` {clip_url, isolated_url?, spectrogram_url, spec_meta {px_per_s, f_min, f_max, mel}, duration_s, snr_db, regions[{t0, t1, f0, f1, label, score}], attribution_url?, top[], noise_p, **evidence[]** (Dirichlet evidence, used by the browser-side what-if fusion)}
- `ImageEvidence` {url, thumb_url, boxes[], quality {blur, brightness, ir, occlusion}, top[], heatmap_url?, evidence[]}
- `Fusion` {bucket, reason, top[], prediction_set[], weights {audio, image, tabular} (ecology is a flag only, never a fusion weight — see `05`), conflict, threshold, closest_known {name, similarity}}
- `Cluster` {id, size, sites, nights, recurrence[], bio_purity, artefact_p, taxonomy_placement, traits, exemplars[], priority}
- `PriorityBreakdown` {score, novelty, recurrence, ecological_anomaly, signal_clarity, cross_modal_support, iucn_weight}
- `Soundscape` {id, duration_s, tiles[], detections[{t0, t1, label, score, bucket}]}
- Plus `Overview`, `Trends`, `DataHealth`, `Metrics` (including per-item scores for the threshold slider) and `AnalyzeEvent`.

### Endpoints
- `GET /api/overview`
- `GET /api/observations?bucket&modality&site&from&to&conf_min&missing&conflict&q&cursor`
- `GET /api/observations/{id}`
- `GET /api/clusters[/{id}]`
- `GET /api/map`: columnar JSON
- `GET /api/soundscapes/{id}`
- `GET /api/inbox`, `PATCH /api/inbox/{id}`
- `POST /api/feedback` (P2: triggers head retraining)
- `GET /api/trends`, `GET /api/data-health`, `GET /api/metrics`
- `POST /api/analyze` → `GET /api/analyze/{job}/events` (SSE)
- `/media/*`: WebP spectrograms and tiles, thumbnails, isolated audio, attribution maps

### Serving and fallback
- **One process for the demo:** FastAPI serves the SPA, `/api` and `/media`. Models are warmed on the RTX 5050 at startup.
- **Snapshot fallback:** `make snapshot` exports every GET response. The `snapshot` build runs **with no backend**; live analysis is disabled with a note, and the what-if fusion still works because it runs in the browser.

## Planned code layout
```
~/Projects/WORK/ooty/
  api/      main.py, schemas.py, routes/, analyze.py (SSE wrapper), export_snapshot.py
  web/
    CLAUDE.md            agent rules
    specs/<feature>.md   spec cards
    src/app/  components/ui/  components/evidence/
    src/features/  overview feed observation discover inbox soundscape analyze trust data-health ecology story compare
    src/lib/  api.ts  api-types.ts (generated)  schemas.ts (zod)  fusion.ts (browser-side Dempster–Shafer)  format.ts  buckets.ts
    src/mocks/  handlers.ts  fixtures/  generate-fixtures.ts
    src/i18n/  en.json  ta.json
    e2e/  demo.spec.ts  routes.spec.ts (screenshots)
```

## Timeline (24 h; both from H0; ~3 agent sessions each)
| Hours | FE-1 (D) agents | FE-2 agents | Human focus |
|---|---|---|---|
| **H0–H1.5: Wave 0 (foundation, done in order)** | Scaffold + pinned versions; tokens + core components + `/dev/gallery`; `CLAUDE.md` | `schemas.py` + generated TS types; fixture generator; FastAPI skeleton serving fixtures; MSW | Agree the contract with A/B/C; write the spec cards |
| **H1.5–H6: Wave 1 (P0 screens)** | Shell + Overview · Evidence board audio panel · Evidence board right column + image panel | Feed · Discovery map + cluster detail · API over DuckDB + snapshot export | Review screenshots; checkpoints at H2 and H4 |
| **H6–H11: Wave 2 (P0 finish + P1)** | Inbox · Story mode + Tamil · Data health | Live analysis (UI + SSE wrapper over B/C's inference) · Trust + threshold slider · Soundscape explorer · Ecology | D runs the Adaption jobs; checkpoints at H6, H8, H10 |
| **H11–H15: Integration** | Wire real gold data into FE-1's screens; fix contract drift | Real data into the API; organiser data at 12:00 flows through unchanged | Cross-check UI numbers against the gold data (H14) |
| **H15–H18: Wave 3 (P2 wow)** | What-if fusion · Compare mode · Presentation mode | Feedback loop · Lasso → candidate cluster · Field report | Pick hero items with the team (H17); write the story script |
| H18–H19: Hardening | Projector and Tamil checks | End-to-end demo path, offline test, performance | — |
| **H19 freeze → H21** | Bug fixes only | Snapshot build | Record the backup video |

**What the frontend needs from the ML side, and when:**
- **H1:** the contract
- **H10:** the first gold export (observations + buckets + audio evidence)
- **H14:** clusters, map coordinates, priorities, soundscape detections
- **H16:** metrics with per-item scores, cached EN/TA explanations, `/api/analyze` on the GPU, and the head-retrain function (for P2)

## Verification
- **Every agent session:** `pnpm typecheck && pnpm lint && pnpm test && pnpm shot <route>` passes before review.
- **Every checkpoint:** `main` builds, and the Playwright demo path passes against the **snapshot build**.
- **End-to-end:**
  - the 9 story steps at 1920×1080 and 1366×768, with screenshots
  - Tamil renders without missing-glyph boxes
  - the what-if toggles change the bucket for the hero observation as expected
  - the threshold slider moves the metrics
- **Unit tests:** `fusion.ts` matches the Python fusion on 20 fixture cases (same bucket, conflict within 1e-6). Formatters and zod schemas are tested against the fixtures.
- **Offline:** with the network unplugged, the app, map and what-if still work; cold start under 10 s.
- **Performance:**
  - the 20k-point map pans and lassos smoothly
  - the initial JS is under 300 KB gzipped (ECharts and MapLibre lazy-loaded)
  - spectrograms are under 150 KB each
- **Live analysis:** 3 sample files complete end to end on the RTX 5050, with each stage visible and clear error messages.
- **Before the freeze:** a projector check in presentation mode.

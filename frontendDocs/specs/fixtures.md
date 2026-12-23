# Spec card: fixtures generator

| Owner | Tier | Wave | Time box | Route | Folder |
|---|---|---|---|---|---|
| FE-2 | P0 | 0 | 60 min | — | `api/fixtures/` → writes `web/src/mocks/fixtures/` and `data/mock_media/` |

**Goal** — realistic, internally consistent mock data and media so every screen can be built before the models exist.

**Build** — `python api/fixtures/generate.py --seed 2026` (numpy, Pillow, soundfile). Deterministic.

**Contents**
| File | Content |
|---|---|
| `sites.json` | 8 synthetic sites inside the Nilgiris box (lat 11.1–11.75, lon 76.2–77.15), elevations 900–2,600 m, e.g. "Mukurthi grassland", "Avalanche shola", "Doddabetta slope", "Kotagiri edge", "Masinagudi scrub" — **marked synthetic** |
| `observations.json` | 600 observations: 420 audio-only, 150 image-only, 30 both; buckets ≈ known 55% · unfamiliar 12% · ambiguous 13% · noise 20%; every bucket assigned by running the rules in `05` on the generated evidence (so data is consistent) |
| `clusters.json` | 12 clusters (3 artefact-like with high `artefact_p`), recurrence over 1–6 nights, 24-value hour histograms |
| `map.json` | 20,000 points (600 linked to observations), known anchors for 15 species |
| `inbox.json` | 25 items ranked by `PriorityBreakdown` (Blueprint weights) |
| `soundscapes.json` | 3 soundscapes × 240 s with overlapping detections |
| `overview.json`, `trends.json`, `data_health.json`, `metrics.json` | Consistent with the above; metrics include `item_scores` for 400 test items |
| `fusion-cases.json` | 20 hand-checked cases covering every row of `05` § 6 |
| `analyze-events.json` | A scripted SSE sequence for the live analysis mock |

**Species** (Dataset Plan v5) — mammals: sambar, wild boar, Indian muntjac, Asian elephant, tiger, Asian palm civet, Nilgiri tahr, Nilgiri langur, Indian giant squirrel, gaur, bonnet macaque, three-striped palm squirrel; reptiles (image-only): Bengal monitor (*Varanus bengalensis*), oriental garden lizard (*Calotes versicolor*), Indian rat snake (*Ptyas mucosa*), spectacled cobra (*Naja naja*), Russell's viper (*Daboia russelii*), keeled grass skink (*Eutropis carinata*); amphibians: Asian common toad (*Duttaphrynus melanostictus*), Indian bullfrog (*Hoplobatrachus tigerinus*), common tree frog (*Polypedates maculatus*), Indian skipper frog (*Euphlyctis cyanophlyctis*); insects (audio-only): a field cricket, a katydid and a cicada from InsectSet459. Unfamiliar examples: bush frogs (*Raorchestes*), night frogs (*Nyctibatrachus*), Western Ghats flying lizard (*Draco dussumieri*). Birds appear only as non-target sounds in soundscapes. Replace keys with the frozen split keys once E1b has run.

**Media** — per audio observation: a 5 s synthetic call (frequency-modulated chirps + pink noise, rain-like noise for noise items) as `.ogg`, its spectrogram WebP rendered with the exact rules in `04` § 4 (magma, 100 px/s, 256 px, HTK mel), an isolated version (noise removed), an attribution PNG. Per image observation: a 1280×960 placeholder (gradient + silhouette box + "MOCK" watermark), thumbnail, boxes.

**Acceptance criteria**
1. Re-running with the same seed gives byte-identical JSON.
2. Every observation passes the zod schemas; every bucket matches `fusion.ts` on its own evidence.
3. All media files exist and stay within the size limits in `04`.
4. Every mock image carries a visible "MOCK" watermark.

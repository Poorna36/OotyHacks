# OotyHacks — Research

**Ooty Hacks 2026 · Mission 02 — "Beyond the Canopy": Multimodal AI for Biodiversity Discovery & Unknown Species Recognition**

This file collects the team's research, with one section per teammate. It started as the (empty) `research.md` on the `research` branch of `Poorna36/OotyHacks`.

| Section | Author | Status |
|---|---|---|
| [Piyush — research](#piyush--research) | Piyush | Done up to 19 Dec 2026, before the event starts |
| *(add your section below)* | | |

---

# Piyush — research

**Last updated:** 19 Dec 2026 · **Status:** research finished and reviewed; nothing downloaded or built yet (that starts on the team's go).

This section explains **everything** we researched and decided: the problem, which datasets exist and which we chose, which models we chose and why, how the pipeline, training, fusion and evaluation work, how we use the sponsor (Adaption), the checks we ran on other people's research (Gemini's critique and two teammates' notes), similar projects on GitHub, and the plans. Every important claim says where it comes from. Terms are explained in the glossary (P4).

**Companion files** (in the `ooty` project folder):
- `dataExtraction/` — exact, step-by-step specs for downloading every dataset (keys, commands, checks, fallbacks).
- `frontendDocs/` — the dashboard plan, design system, data contract, fusion maths and 24 spec cards.
- `docs/` — the PDFs reviewed by the team: *Final Dataset Plan v2*, *Data & Training Blueprint v3* and *v4* (v4 is current), *Model Review — ARL & AnimalCLAP*. The *Data Extraction Plan* PDF belongs with `dataExtraction/`. PDFs are shared outside git, not stored in this repository.

> **Update — Dataset Plan v5 (wildlife targets), 19 Dec 2026.** The team moved the **target species from birds to camera-visible wildlife**: **mammals, reptiles and amphibians** (images and audio) plus **insects** (audio). Full plan: `docs/DATASET_PLAN_v5_Wildlife.md`. What changes in this file:
> - **Audio known/unknown species** now come from **AnimalCLAP audio** (Amphibia 42,139 recordings / 557 species; Mammalia 11,322 / 350; Insecta 18,970 / 298, checked live) and **InsectSet459** (26,298 files, 459 Orthoptera + cicada species, CC-BY/CC0). Bats are excluded (ultrasonic). Reptiles are image-only (AnimalCLAP has only 114 reptile recordings).
> - **BirdCLEF 2024 stays, with a new role:** ≤ 60 auxiliary (non-target) bird species for outlier exposure, plus the 150 Western Ghats soundscapes for self-training and the demo.
> - **Images** add Indian reptiles and amphibians from iNaturalist (Bengal monitor, garden lizard, rat snake, cobra, Russell's viper, skink; toad, bullfrog, tree frog, skipper frog), extra mammals, LILA **SWG** (Bengal monitor in traps) and **California/Ohio/Indiana Small Animals** (herps in real trap frames). PIR camera traps trigger poorly on cold-blooded animals, so herps are trained on photos and tested on trap frames.
> - **Shared species across modalities** (Asian common toad, wild boar, muntjac, sambar, palm squirrel) give real species-level fusion pairs, which the bird-audio / mammal-image plan could not.
> - **Location prior:** the bird-only BirdNET Geomodel is dropped; GBIF record density per class + DEM elevation is the prior (SINR as a stretch goal).
> - **Insect choruses** are broadband like rain, so the noise gate must use periodicity/pulse rate, not only spectral flatness.
>
> Sections P0, P5, P7, P9 and P12 below are updated. Earlier sections (P3, P18–P20) are kept as the historical record of how the plan evolved; their bird-specific details describe the v4 plan.

## Contents
- [P0. Summary on one page](#p0-summary-on-one-page)
- [P1. The problem](#p1-the-problem)
- [P2. Our angle: "Shola", an AI that knows when it doesn't know](#p2-our-angle-shola-an-ai-that-knows-when-it-doesnt-know)
- [P3. How the research was done, and how the plan evolved](#p3-how-the-research-was-done-and-how-the-plan-evolved)
- [P4. Glossary](#p4-glossary)
- [P5. Datasets](#p5-datasets)
- [P6. Data-quality findings (things that would have broken the project)](#p6-data-quality-findings-things-that-would-have-broken-the-project)
- [P7. Models](#p7-models)
- [P8. The pipeline, step by step](#p8-the-pipeline-step-by-step)
- [P9. Species splits: how we fake "unknown species" honestly](#p9-species-splits-how-we-fake-unknown-species-honestly)
- [P10. Training recipe](#p10-training-recipe)
- [P11. Fusion and the four buckets (with a worked example)](#p11-fusion-and-the-four-buckets-with-a-worked-example)
- [P12. Discovery, ecology, priority and explanations](#p12-discovery-ecology-priority-and-explanations)
- [P13. Evaluation protocol](#p13-evaluation-protocol)
- [P14. The sponsor: Adaption](#p14-the-sponsor-adaption)
- [P15. Organiser data at 12:00](#p15-organiser-data-at-1200)
- [P16. Hardware and compute](#p16-hardware-and-compute)
- [P17. Plan, roles and timeline](#p17-plan-roles-and-timeline)
- [P18. Fact-check of Gemini's critique](#p18-fact-check-of-geminis-critique)
- [P19. Review of the teammate's research (requirements A–F)](#p19-review-of-the-teammates-research-requirements-af)
- [P20. Review of the friend's model research (ARL, AnimalCLAP, SmartWilds)](#p20-review-of-the-friends-model-research-arl-animalclap-smartwilds)
- [P21. Similar projects and prior work](#p21-similar-projects-and-prior-work)
- [P22. Open questions and things still to verify](#p22-open-questions-and-things-still-to-verify)
- [P23. Sources](#p23-sources)

---

## P0. Summary on one page

**What we build.** A biodiversity *discovery triage* platform for the Nilgiris (the Western Ghats around Ooty). It listens to field audio and looks at camera-trap photos, and puts every observation into exactly one of the four buckets the problem statement asks for: **Known species**, **Unfamiliar biological signal** (possible new species), **Noise / false trigger**, or **Ambiguous**. It never forces an unfamiliar animal into a known species name. It explains each decision with evidence, groups unfamiliar signals into clusters, and ranks what a scientist should look at first.

**The key decisions, each with the main reason:**

| Decision | Main reason (evidence in later sections) |
|---|---|
| **Perch 2.0** (Google DeepMind) as the frozen audio encoder | Best published results on both bioacoustics benchmarks (BirdSet ROC-AUC 0.908, BEANS accuracy 0.841); best at clustering and new classes in an independent 15-model comparison |
| **MegaDetector → BioCLIP 2** for camera traps | MegaDetector removes empty frames and finds every animal; BioCLIP 2 leads camera-trap benchmarks (zero-shot 53.9 vs 31.7 for BioCLIP) and understands taxonomy text |
| **AnimalCLAP audio + InsectSet459** as the core audio datasets (v5) | Tens of thousands of labelled frog, mammal and insect recordings with full taxonomy and licences; matches the camera-visible target taxa |
| **BirdCLEF 2024** for auxiliary birds + soundscapes (v5 role) | 8,444 unlabelled Western Ghats soundscapes — the only large public audio set from our region; birds become non-target outliers |
| **WCS Camera Traps** (real trap photos) + **iNaturalist** for Nilgiri endemics, reptiles and amphibians + **LILA SWG / Small Animals** for herps in real traps (v5) | Real night, blur, occlusion and ~592k empty frames — exactly what the judges score; iNat photos are too clean |
| **GBIF Nilgiris download** (748,666 records) + **DEM elevation** + **IUCN via GBIF** | Real "who was seen where and when" for the ecology check; only 0.27% of GBIF rows have an elevation, so we look it up from a terrain model |
| **ESC-50**, regrouped | Noise bank (rain, wind, engines) — but crickets and chirping birds are biological and must not be "noise" |
| **SmartWilds** (real synchronised audio + camera, CC0) | The only openly licensed paired data: used to fit and test the fusion, not to train species |
| **Three-way species split** (known / validation-unknown / test-unknown) | No open-set method wins everywhere, so we must choose one on held-out unknowns that are *not* the test set |
| **Self-training on soundscapes** (pseudo-labels) as the self-supervised part | What the BirdCLEF 2024 winners did: 59.27 → 67.45 AUC for the 2nd-place single model |
| **Evidential fusion (TMC) weighted by reliability (QMF) and data quality** | A missing modality drops out automatically; disagreement between audio and image is measured, not hidden |
| **Generalized Category Discovery** clustering for unknowns | The standard, measurable protocol (accuracy on old vs new classes), with HDBSCAN as comparison |
| **AnimalCLAP or BioLingual** as a taxonomy-and-traits head | Names the likely family/genus of an unknown and predicts traits (e.g. nocturnal) |
| **Adaption** for text and tables only | Its products are text/tabular: grounded explanations, a before/after data-quality report, Tamil translation |
| **React + TypeScript dashboard**, precomputed data + live upload | The judges score explainability and functionality; the dashboard is where they see it |

**Why this wins:** most teams will build "a classifier plus a dashboard". We *measure* unknown-species detection on species we deliberately hid, show calibrated uncertainty, prove the fusion works when a sensor is missing, and turn conflicts into findings ("a leopard walked past while a bird sang overhead").

---

## P1. The problem

Source: `PS2_1.pdf` (Mission 02, 2 pages). Read in full.

**The task.** Build "an intelligent biodiversity discovery platform capable of analysing wildlife acoustic recordings, camera-trap imagery and heterogeneous ecological datasets to identify known species, detect unfamiliar biological patterns and prioritise unusual observations for scientific investigation. The platform must recognise uncertainty, distinguish environmental noise from biological signals and correlate evidence across multiple data sources."

**Themes it names:** multimodal AI, acoustic signal processing, self-supervised learning, open-set recognition, unsupervised clustering, explainable AI.

**Data we will be given (§3):** wildlife acoustic recordings · environmental noise recordings · camera-trap imagery · species reference and taxonomic information · acoustic signal features (tables) · ecological and environmental metadata. It warns: "incomplete records, inconsistent formats, unlabelled observations, imbalanced species distributions and misleading environmental signals."

**Requirements (§4):**

| | Requirement | What it means in practice | Where we answer it |
|---|---|---|---|
| A | Data preprocessing & integration | Mix audio, images and tables; fix missing values, duplicates, inconsistent labels; extract biological features; join ecological information from independent sources | P6, P8 |
| B | Acoustic & visual recognition | Recognise known species from calls and photos; detect overlapping calls and several animals in one frame; separate noise from real calls; cope with low-quality, blurred, partly hidden observations | P7, P10 |
| C | Multimodal intelligence | Combine audio, image and ecological evidence; resolve conflicts; stay reliable when a modality is missing; judge ecological plausibility | P11, P12 |
| D | Self-supervised learning & pattern discovery | Learn from unlabelled data; find recurring patterns; cluster unfamiliar observations; tell biology apart from environmental artefacts | P10, P12 |
| E | Open-set recognition & novelty | Distinguish known species / unfamiliar biological / noise / ambiguous; **never force unfamiliar observations into known categories** | P9, P11 |
| F | Ecological intelligence & explainability | Analyse distributions and unusual patterns; check predictions against habitat; confidence scores and evidence-based explanations; prioritise for scientists | P12 |

**Dashboard (§5):** species results · acoustic signals and spectrograms · camera-trap observations · unknown biological clusters · biodiversity trends and ecological correlations · prediction confidence and investigation priorities.

**Judging (§6):** accuracy of known species recognition · effectiveness of unknown species detection · multimodal data integration · noise resilience and uncertainty handling · quality of biological pattern clustering · explainability and scientific reasoning · overall functionality and innovation.

**Event facts and constraints:**
- 24 hours, in person, teams of up to 4. Postponed to **19–20 Dec 2026**.
- The organisers release **their own dataset at 12:00** on event day; until then we build on public data.
- Sponsor: **Adaption** (extra points for using it).
- Team GPU: **RTX 5050, 8 GB** (laptop).

---

## P2. Our angle: "Shola", an AI that knows when it doesn't know

*Shola* is the name of the montane forest–grassland mosaic of the Nilgiris. Three traits set the project apart:

1. **It refuses to force a label.** The bucket is the headline, never a guessed species. For an unfamiliar call the app says "Unfamiliar biological signal — closest known: Nilgiri Flycatcher, similarity 0.41, below our threshold 0.62", not "Nilgiri Flycatcher (41%)".
2. **It checks ecological plausibility.** "Sounds like species X, but X has never been recorded above 1,000 m and this is at 2,300 m in March" → a flag. The flag never deletes or changes the decision, because a range anomaly might be exactly the discovery the brief wants.
3. **It proves that unknown detection works.** We hide real species from training and report how well the system flags them (AUROC, false-known rate), plus clustering quality on those hidden species. Almost no team will measure this.

The "AI + datasets" theme gets its own deliverable: a cleaned, documented benchmark — working name **"Nilgiri Open-Set Bench"** — with the hidden-species splits, noise mixed in at fixed signal-to-noise levels, degraded images, missing-modality cases and a data-health report. We publish manifests and code only (the licences forbid re-hosting the audio).

---

## P3. How the research was done, and how the plan evolved

**Method.**
- **Papers read at the source** (arXiv, CEUR-WS, bioRxiv). Papers with Code could not be used: Meta shut it down in July 2025, and it now redirects to Hugging Face Trending Papers, which has no leaderboards.
- **Depth is recorded for every source:** full text, partial (main text or key tables), abstract only, secondary write-up, live query, or blocked. Numbers taken from summaries rather than the paper text are marked "(reported)".
- **Live checks** on 19 Dec 2026 against the real services: GBIF (occurrence counts, species matching, IUCN categories), LILA (WCS species list, taxonomy mapping), Hugging Face (SmartWilds file counts, AnimalCLAP and BioLingual releases), GitHub (ESC-50 metadata, repos), Open-Meteo (elevation).
- **Code checked** where it matters: whether weights and code are really released, licences, activity.

**How the plan evolved (each step kept what survived the evidence):**

| Step | What happened | What changed |
|---|---|---|
| 1. Verbal plan | Read the PS and Adaption docs; proposed "Shola" with many models (Perch, BirdNET, BEATs, DINOv2, SimCLR), energy + Mahalanobis + kNN scores, conformal prediction, Grad-CAM, a 6-tab app, 12+ datasets | The core angle (4 buckets, ecology check, hidden-species evaluation) never changed |
| 2. Gemini critique checked (P18) | Gemini said the scope was too big | Cut to one encoder per modality, ~5 core datasets, Perch 2.0 chosen on evidence; BirdCLEF 2025 dropped (Colombia) |
| 3. 24-hour plan | Organisers gave no dataset in advance | Bring our own data; the benchmark becomes a deliverable |
| 4. Teammate's research reviewed (P19) | Strong notes on A–F | ~70% adopted (data-health panel, noise gate on their noise, co-occurrence case, B×K buckets, noise-subspace projection); some changed; 5 items left out |
| 5. Dataset Plan v2 | Every dataset claim checked live | 17 corrections (P6); DEM elevation; IUCN via GBIF; exact splits; licensing plan |
| 6. Blueprint v3 | 30+ papers, repos and live queries read properly | Real camera traps (WCS); three-way splits; BirdCLEF winners' recipe; GCD clustering; published calibration; evidential fusion; a data-engineering layer |
| 7. Friend's model research reviewed (P20) | ARL, AnimalCLAP, SmartWilds | Blueprint v4: TMC × QMF fusion; AnimalCLAP/BioLingual head; SmartWilds promoted to core; leakage caveat |
| 8. Data Extraction Plan + `dataExtraction/` docs | How to download everything | 13 steps (E0–E12), keys, owners, checks, fallbacks |
| 9. Frontend plan + `frontendDocs/` | Dashboard for an AI-assisted team | React + TS, 24 spec cards, data contract, fusion maths shared by backend and browser |

---

## P4. Glossary

| Term | Meaning |
|---|---|
| **Open-set recognition** | Classifying known classes while *rejecting* inputs from classes never seen in training, instead of forcing them into a known class |
| **OOD (out-of-distribution) score** | A number saying how unlike the training data an input is; high = probably unknown |
| **Embedding** | A vector (list of numbers) a model produces for a clip or image; similar sounds/animals get nearby vectors |
| **Frozen encoder** | A pretrained model used as-is (no retraining); we only train small "heads" on its embeddings |
| **Head / linear probe / prototype head** | A small classifier on top of embeddings. A prototype head stores one mean vector per class and picks the nearest |
| **Pseudo-labels / self-training** | Using the model's own confident predictions on unlabelled data as soft labels, then retraining — the self-supervised part of our plan |
| **Calibration** | Making "80% confident" actually mean right 80% of the time. **Temperature scaling** divides logits by one number T; **Platt scaling** fits a small logistic curve per class |
| **ECE** | Expected calibration error: the average gap between confidence and accuracy (lower is better) |
| **AUROC** | Area under the ROC curve for "known vs unknown": 0.5 = guessing, 1.0 = perfect |
| **FPR@95TPR** | False-positive rate when 95% of unknowns are caught (lower is better) |
| **False-known rate** | Share of unknown-species items that got a known species name — the error the brief forbids |
| **Open-set macro-F1 / OSCR** | Scores that combine known-class accuracy with unknown rejection |
| **Near / far unknown** | Near = shares a genus or family with a known species (hard); far = its family is absent (easier) |
| **AMI** | Adjusted mutual information: how well clusters match true classes (0 = random, 1 = perfect) |
| **GCD** | Generalized Category Discovery: cluster a mix of known and new classes; score accuracy on All / Old / New classes after Hungarian matching |
| **HDBSCAN / UMAP** | A density-based clustering method / a method that squeezes embeddings into 2-D (or a few dimensions) for plotting and clustering |
| **Dirichlet evidence, belief b, uncertainty u** | In evidential learning a model outputs non-negative "evidence" per class; it becomes beliefs plus one leftover uncertainty mass (P11) |
| **Dempster–Shafer combination** | A rule for combining two such opinions; it also yields a *conflict* number C |
| **QMF energy score** | Uncertainty from a model's logits, E = −logsumexp(logits); higher = less sure. QMF lowers a modality's weight as E rises |
| **SNR** | Signal-to-noise ratio in dB; 0 dB = call and noise equally loud |
| **PCEN** | Per-channel energy normalisation, a spectrogram treatment that suppresses steady background noise (we use it for display only) |
| **Spectrogram / mel scale** | A picture of sound: time on x, frequency on y, loudness as colour; mel spacing matches hearing |
| **Bronze / silver / gold** | Data layers: raw as downloaded / cleaned and validated / final splits, embeddings and features |
| **Manifest** | One record per file: source, hash, licence, attribution, split — so every result is reproducible |
| **GBIF** | Global Biodiversity Information Facility: a database of species occurrence records (who was seen where and when) |
| **DEM** | Digital elevation model: a terrain grid giving elevation for any coordinate |
| **IUCN category** | Red List threat status: CR, EN, VU, NT, LC, DD (data deficient), NE (not evaluated) |
| **MegaDetector** | A camera-trap detector that draws boxes around animals, people and vehicles |
| **Leakage** | Test information sneaking into training or tuning, making results look better than they are |

---

## P5. Datasets

### P5.1 What we needed
One dataset per job: (1) labelled audio of target species (frogs, mammals, insects in v5), (2) unlabelled local soundscapes for self-supervised learning and clustering, (3) noise, (4) real camera-trap images including bad ones, (5) where/when species occur, (6) elevation, (7) threat status, (8) real *paired* audio + camera data to test fusion, (9) text data for the sponsor's tools.

### P5.2 The final stack

| ID | Dataset | Role | What we pull | Licence | Status |
|---|---|---|---|---|---|
| D1 | **BirdCLEF 2024** (Kaggle) | **Auxiliary (non-target) birds**; unlabelled Western Ghats soundscapes | ≤ 600 clips + 150 soundscapes, ≈ 1 GB | Competition rules; per-clip Xeno-canto licence; never re-host | Core (v5 role) |
| D2 | **ESC-50**, regrouped | Noise bank; out-of-taxon probes | All 2,000 clips, 0.6 GB | CC BY-NC 3.0 | Core |
| D3 | **GBIF**, Nilgiris core box | Location/month/elevation priors; species list; messy-data demo; Adaption input | 748,666 rows | Per dataset; cite the download DOI | Core |
| D4 | **WCS Camera Traps** (LILA) | Real camera traps: known/unknown mammals, empty and night frames | ≈ 2.3k frames, ≈ 1 GB | CDLA-Permissive 1.0 | Core |
| D5 | **iNaturalist** via GBIF | Indian mammals, reptiles, amphibians missing from WCS (known, unknown, demo) | ~25 species × ≤ 120 photos | CC0 / CC-BY / CC-BY-NC per photo | Core (widened in v5) |
| D6 | **IUCN** via the GBIF API | Threat weight in the priority score | One category per species | Use only; don't redistribute | Core |
| D7 | **Elevation** (Open-Meteo, Copernicus DEM) | Elevation for every coordinate | Unique coordinates | Free; credit Copernicus | Core |
| D8 | **Adaption corpora** | Explanations, preference pairs, data-quality report, Tamil | 1,000 + 500 rows | Ours; labelled synthetic | Core (sponsor) |
| D9 | **SmartWilds** | Real synchronised audio + camera: fit and test fusion | 24 h slice ≈ 0.45 GB | CC0 | Core since v4 |
| D10 | **AnimalCLAP audio** | Known, unknown and auxiliary frogs, mammals (no bats), insects | ≈ 2,000 clips trimmed to ≤ 60 s | Mostly CC-BY-NC per clip; never re-host | Core (v5) |
| D11 | **InsectSet459** | Insect (Orthoptera, cicada) species | ≈ 400 clips of 26,298 | CC-BY / CC0 | Core (v5) |
| D12 | **LILA SWG + Small Animals** | Bengal monitor and herps in real trap frames; herp val-unknowns; trap-domain test | ≈ 800 frames | Per dataset (verify) | Core (v5) |
| O1 | **Organiser data** (12:00) | Becomes the primary data | ? | Organiser terms | Event day |

Total workspace ≈ 7.5 GB in v5 (≈ 5.8 GB in v4) including model weights for AnimalCLAP and BioLingual; keep ≥ 20 GB free with the Python environment.

### P5.3 Each dataset explained

**D1 — BirdCLEF 2024.** The 2024 LifeCLEF/Kaggle bird-sound competition was about the Western Ghats. It has **24,459 training clips of 182 bird species** (5 to 500 recordings per species, from Xeno-canto, 32 kHz OGG) and **8,444 unlabelled 4-minute soundscapes recorded at Western Ghats sites** (source: BirdCLEF 2024 papers on CEUR-WS). Metadata per clip: eBird code, secondary labels (other birds audible), call type, latitude/longitude, recordist, licence, quality rating 0–5.
- *Why:* nothing else gives labelled local birds *and* local unlabelled soundscapes. The soundscapes are what self-training and clustering need.
- *Size:* one project report gives 23.4 GB for the full archive (7.8 GB clips + 15.6 GB soundscapes; average soundscape ≈ 1.85 MB). So we download file by file: 150 soundscapes ≈ 280 MB (≈ 10 h of audio) instead of 15–20, which would be too little for pseudo-labels or stable clusters.
- *Access:* every teammate who downloads must accept the competition rules on Kaggle, or downloads fail with 403.
- *Fallback:* BirdSet on Hugging Face (global Xeno-canto, 89.8k recordings in its XCM subset), filtered to the BirdCLEF 2024 species.
- *A side note:* a public Kaggle notebook for this competition scored 0.655 on the private leaderboard by running already-trained models. We can't use such models — they were trained on all 182 species, including our hidden "unknowns". The useful idea from it: inside a Kaggle notebook the data is already mounted (`/kaggle/input/birdclef-2024`), so Perch embeddings can be computed there with a free GPU if downloads are slow.

**D2 — ESC-50.** 2,000 five-second clips, 50 classes × 40, five folds, 44.1 kHz, CC BY-NC 3.0. Classes come in five groups: animals; natural soundscapes and water; human non-speech; interior/domestic; exterior/urban.
- *The trap (checked in `meta/esc50.csv`):* class 13 is **crickets** and class 14 is **chirping_birds**, inside "natural soundscapes". They are biological. Removing only the animal classes 0–9 (as the teammate's notes and the original plan suggested) would teach the noise gate to reject insects and birds.
- *Our regrouping:* animals 0–9 + crickets + chirping_birds → **probes** (biological, but not our species — they should land in "Unfamiliar biological", never "Noise"). Rain, sea waves, crackling fire, water drops, wind, pouring water, thunderstorm → **abiotic noise**. Human non-speech, domestic and machines (chainsaw 41, engine 44, hand saw 49…) → **human noise**, which also feeds disturbance alerts.
- *Folds:* folds 1–4 train the noise gate, fold 5 tests it (ESC-50's folds keep clips from one source recording together).

**D3 — GBIF, Nilgiris core box (11.10–11.75 N, 76.20–77.15 E).** GBIF aggregates sightings (eBird, iNaturalist, museums). Live counts for the box (19 Dec 2026):

| Class | Records | Species |
|---|---|---|
| Aves (birds) | 715,953 | 449 |
| Magnoliopsida (plants) | 13,446 | — |
| Insecta | 8,853 | — |
| Mammalia | 3,940 | 87 |
| Amphibia | 491 | 42 |
| **All** | **748,666** | |

| Who supplied the records | Records |
|---|---|
| eBird Observation Dataset | 705,231 (94%) |
| iNaturalist research-grade | 17,582 |
| SeasonWatch (tree phenology) | 4,428 |
| Machine observations | 36 |
| Rows with an elevation value | **1,989 (0.27%)** |
| Rows with coordinate uncertainty ≤ 1 km | 19,685 |

- *What this tells us:* the registry is 96% birds and 94% eBird. Bird priors will be strong; mammal priors rest on only 3,940 records, so we show them with wider uncertainty. That observer bias is itself a Data Health finding for the judges.
- *How we get it:* the GBIF download API (needs a free account) gives one citable file with a DOI. We deliberately apply **no quality filters**: cleaning the messy rows is our requirement-A demo. The file is tab-separated with no quote character (read with `sep="\t"`, no quoting).
- *Name:* the box is the Nilgiris district / Ooty plateau, not the whole Nilgiri Biosphere Reserve (which reaches into Kerala and Karnataka). We call it the "Nilgiris core box".

**D4 — WCS Camera Traps (LILA BC).** Wildlife Conservation Society camera-trap images from Asian sites, COCO Camera Traps metadata, downloadable image by image from a public bucket, CDLA-Permissive. Live species counts:

| Species | Images | Our role |
|---|---|---|
| Indian muntjac *Muntiacus muntjak* | 4,895 | Known |
| Wild boar *Sus scrofa* | 1,398 | Known |
| Sambar *Rusa unicolor* | 617 | Known |
| Leopard *Panthera pardus* | 470 | Test-unknown (near) |
| Asian elephant *Elephas maximus* | 325 | Known |
| Tiger *Panthera tigris* | 321 | Known |
| Leopard cat *Prionailurus bengalensis* | 246 | Test-unknown (near) |
| Asian palm civet *Paradoxurus hermaphroditus* | 185 | Known |
| Dhole *Cuon alpinus* | 185 | Test-unknown (far) |
| Small Indian civet *Viverricula indica* | 88 | Test-unknown (near) |
| Gaur *Bos gaurus* | 3 | Too few → from iNaturalist |
| Empty frames | 591,874 | Noise (we take 300 day + 300 night) |

- *Why it replaced degraded iNaturalist photos (v3):* the judges score "low-quality, blurred and partially obstructed observations". Blurring clean photos only simulates that; WCS frames are the real thing — infrared nights, motion blur, half-visible animals, about half of all frames empty.
- *Known label noise:* WCS labels are given per *sequence* of frames, so an empty frame can carry an animal label. MegaDetector re-checks these frames; that becomes our live "inconsistent annotations" example (requirement A).
- *Alternative:* SWG Camera Traps (Vietnam/Laos, 2.04M images, 982 locations, 12.98% empty, CDLA-Permissive).

**D5 — iNaturalist photos via GBIF.** Research-grade photos for the four Nilgiri endemics WCS lacks. Images available in a wider Western Ghats box (8–21 N, 73–78 E), checked live: **Nilgiri tahr 414, Nilgiri langur 527, Indian giant squirrel 1,560, gaur 1,178**. We take 100 each, keep each photo's own licence and rights holder, and mark them `domain=photo` because they are cleaner than camera-trap frames; we report their performance on trap frames separately.

**D6 — IUCN via GBIF.** `api.gbif.org/v1/species/{key}/iucnRedListCategory` returns the category with no IUCN token. The manual CSV export from iucnredlist.org needs an account, and IUCN restricts redistribution, so we cache it privately and never publish it. Live examples: Nilgiri tahr **EN**, Nilgiri langur VU, sambar VU, Asian elephant EN, leopard VU, dhole EN, Indian giant squirrel LC; Nilgiri laughingthrush **NT** (older sources say EN — never type statuses by hand).

**D7 — Elevation from a DEM.** Because only 0.27% of GBIF rows carry an elevation, we look elevation up from coordinates with the Open-Meteo elevation API (Copernicus 90 m DEM). Live check: Ooty → **2,236 m**. Batches of 100 coordinates, rounded to 0.001°, about one request per second. Elevation is capped at **2,640 m**: the highest point, Doddabetta, is 2,637 m (the original plan said 2,670 m).

**D8 — Adaption corpora.** Our own synthetic text data (P14): 1,000 explanation pairs, 500 preference pairs, a before/after quality report on raw GBIF, Tamil translations. Every row is labelled synthetic and checked against D3/D6.

**D9 — SmartWilds.** Synchronised camera traps and acoustic recorders from a four-day deployment at The Wilds, Ohio (a 220-acre pasture; arXiv 2509.18894). Live on Hugging Face: `imageomics/thewilds_bioacousticmonitors` (**317 files, 6.3 GB, CC0**) and `imageomics/thewilds_cameratraps` (**20,023 files, CC0**). (The Cross-Modal Corroboration paper counts about 5.8k acoustic recordings — a different counting unit; check on download.)
- *Why core:* it is the only openly licensed *real* paired audio + camera dataset. We use a 24-hour slice (≈ 0.45 GB) to fit the fusion's one parameter λ and to measure fused vs single-modality results and missing-modality behaviour.
- *Not used for species training:* wrong region (Ohio fauna) and almost no species labels. We label about 100 paired events (BioCLIP 2 suggestions checked by a person) to fit λ.

### P5.4 Considered and not used

| Dataset | Why not |
|---|---|
| BirdCLEF 2025 | Colombia, not India: wrong ecological priors. (Gemini was right on this) |
| BirdCLEF 2025's multi-taxa idea / Rainforest Connection | Not our region; frogs and insects become probes instead of known classes |
| iNatSounds | Mostly North American and European observations; weak single labels |
| Wildlife Insights | Public projects give labels only; images can't be bulk-downloaded |
| iWildCam / Caltech Camera Traps | Not Asian fauna; WCS covers our species |
| SSW60 | Real audio-visual bird data, but New York species; SmartWilds is the better paired set |
| BirdSet | Kept as the fallback if Kaggle access fails |
| Xeno-canto API directly | Its page blocks automated readers; package docs say a personal API key has been required since 10 Oct 2025. BirdCLEF clips already are Xeno-canto recordings, with licences |
| UrbanSound8K, freefield1010, warblrb10k | ESC-50 already covers abiotic and human noise with clean folds; the organisers also promise their own noise recordings |
| WorldClim, ESA WorldCover | Useful habitat context, but not needed for the core ecology check; stretch only |
| SINR / LE-SINR species range models | Good priors, but no documented point-query API; stretch goal |

---

## P6. Data-quality findings (things that would have broken the project)

Checking the original dataset plan against live sources found **17 problems**. Each became a rule in the pipeline.

| # | Original assumption | What we found (live) | Fix |
|---|---|---|---|
| 1 | Removing ESC-50 animals 0–9 leaves pure noise | Crickets (13) and chirping_birds (14) are biological | Remove 0–9, 13, 14 from noise; keep them as probes |
| 2 | BirdCLEF archive ≈ 35 GB | A report gives 23.4 GB (unconfirmed on Kaggle) | Download per file anyway |
| 3 | 15–20 soundscapes are enough | That's 60–80 min — too little for pseudo-labels or clusters | 150 soundscapes (≈ 10 h, ≈ 280 MB) |
| 4 | Held-out species = "10 related" in one place, "10–15 endemics" in another | Contradictory, and either choice alone biases the score | 6 near + 6 far unknowns, reported separately |
| 5 | The box is the "Nilgiris Biosphere Reserve" | It's the Nilgiris district / Ooty plateau | Renamed "Nilgiris core box"; wider Western Ghats box for images |
| 6 | Elevation from the GBIF `elevation` field | Only 1,989 of 748,666 rows (0.27%) have it | DEM lookup (Ooty = 2,236 m) |
| 7 | Drop records with uncertainty > 10 km | Only 19,685 rows report ≤ 1 km; most eBird rows leave it empty, so the filter keeps them silently; 10 km is far too loose in terrain spanning 300–2,600 m | Keep empty ones but flag them; for elevation envelopes use ≤ 1 km or stationary checklists |
| 8 | Elevation cap 2,670 m (Doddabetta) | Doddabetta is 2,637 m | Cap 2,640 m |
| 9 | Nilgiri tahr and laughingthrush are "critically endangered" | GBIF IUCN endpoint: tahr EN, laughingthrush NT | Use API categories only |
| 10 | "Normalise via GBIF backbone" is solved | Backbone maps *Nilgiritragus hylocrius* → *Hemitragus*, *Bos gaurus* → *Bos frontalis* (gaur merged with gayal), *Sholicola major* → *Myiomela major*, *Montecincla* → *Trochalopteron* | A name-matching table keeps source name, match type, accepted key; display keeps the modern eBird/IUCN name |
| 11 | Recorders capture bats | BirdCLEF has no bats; 32 kHz audio can't capture echolocation (mostly > 20 kHz); Perch 2.0 removed bats | Claim removed |
| 12 | Known species include reptiles and amphibians | No herpetofauna training data; only 491 amphibian records in the box | Frogs and insects become novelty probes |
| 13 | Open-set split for audio only | Images had nothing held out | 4 held-out mammals |
| 14 | "Parse blurry IR frames from the COCO JSON" | The metadata has no blur or IR flags | Pick by heuristics: Laplacian blur, grey-channel IR test, night timestamps |
| 15 | IUCN static CSV from iucnredlist.org | Needs an account and manual export; redistribution restricted | GBIF IUCN endpoint, cached privately |
| 16 | SmartWilds = "Ohio deciduous forest, ~101 GB" | 317 audio files (6.3 GB) + 20,023 camera files on Hugging Face; a 220-acre pasture | 24 h slice ≈ 450 MB |
| 17 | Priority = [w·U + w·(1−P) + w·R] × binary biological gate | A binary gate silently deletes real calls when it's wrong; no recurrence or cross-modal terms; threat undefined for unknowns and NE | Soft biological probability, recurrence and cross-modal terms; threat for unknowns from the regional shortlist (P12) |

**A trap found later (v3):** LILA's shared taxonomy mapping maps the New Zealand dataset's "tahr" (an introduced *Himalayan* tahr) to *Nilgiritragus hylocrius*, the Nilgiri tahr. A pipeline trusting it would label NZ photos as a Western Ghats endemic. Rule: images from outside the Western Ghats can never count as evidence for an endemic, and every name keeps its source and a reviewer flag.

---

## P7. Models

All encoders stay **frozen**: we only compute embeddings once and train small heads on them. Reasons: 24 hours, small labelled data, an 8 GB GPU, and the organiser data arriving at 12:00 — heads retrain in minutes, encoders don't.

### P7.1 Chosen

| Model | Job | Why this one (evidence) |
|---|---|---|
| **Perch 2.0** (Google DeepMind, 2025) | Main audio encoder: 1,536-d embedding per 5 s window at 32 kHz, plus logits for ~14.6k species | Trained on 1.54M recordings of 14,597 species including insects, amphibians and mammals, so non-bird unknowns still get meaningful embeddings. Best published results with no fine-tuning: **BirdSet ROC-AUC 0.908** (Perch 1.0: 0.839), **BEANS accuracy 0.841, mAP 0.504** (NatureLM-audio's BEANS mAP: 0.148). Kather et al. 2025 compared 15 audio extractors: Perch and BirdNET rank first "by a large margin" at clustering and recognising new classes; self-supervised models all scored < 0.31 AMI on birds. Available through `bioacoustics-model-zoo` (MIT) as ONNX on CPU, ≈ 4× faster than TensorFlow, one-line `embed()` |
| **MegaDetector** (Pytorch-Wildlife) | Finds animals, people and vehicles in camera-trap frames; filters empty frames; one box per animal (multi-animal scenes) | The standard camera-trap detector; gives the crops BioCLIP 2 classifies and the box-coverage quality feature |
| **BioCLIP 2** (Imageomics, 2025; ViT-L/14) | Image encoder on crops + zero-shot taxonomy (can guess a genus or family for an unseen species) | Camera-trap benchmark over 5 LILA sets: **zero-shot 53.9** vs BioCLIP 31.7 and SigLIP 33.7; **5-shot 67.7** vs DINOv3 63.3. NCM-Agreement (2025) reached AUROC 93.41 / 95.35 for open-set recognition with frozen BioCLIP 2 on LILA camera traps. Scout (2026): BioCLIP 2 zero-shot 64–85% on real deployments |
| **AnimalCLAP** (ICASSP 2026) *or* **BioLingual** — one-hour A/B decides | Taxonomy-and-traits head for unfamiliar audio: "most likely family Rhacophoridae, genus *Raorchestes*?", plus traits (nocturnal? arboreal?) | AnimalCLAP: on 300 unseen species, top-1 **27.6** / top-5 **53.5** vs general CLAP 1.61 / 5.19; MIT weights (619 MB) and a `species_traits.csv` released. BioLingual: **68.9%** zero-shot top-1 on 1,143 species; one-line Hugging Face pipeline (615 MB). Details in P20 |
| ~~BirdNET Geomodel~~ → **GBIF density per class + DEM** (v5) | Location prior for mammals, reptiles, amphibians and insects | The Geomodel covers birds only, which are non-target in v5. GBIF Nilgiris records per class (mammals 3,940; reptiles and amphibians fewer) with DEM elevation envelopes, shown with wide uncertainty; flag-only. **SINR** (all-taxa range model) is a stretch goal |

### P7.2 Considered and not used

| Model | Why not |
|---|---|
| BirdNET as the main encoder | Strong (tied with Perch in Kather), but Perch 2.0 covers more taxa and has better published benchmarks; BirdNET's geomodel is still used |
| BEATs, Audio-MAE, CLAP, BYOL, SimCLR fine-tuning as the audio encoder | Kather et al.: self-supervised audio encoders cluster worse (< 0.31 AMI). Our self-supervised requirement is met by self-training on soundscapes instead (P10) |
| DINOv2 / DINOv3 | A second image encoder for little gain: BioCLIP 2 beats DINOv3 on camera traps and understands taxonomy |
| SpeciesNet (Google) | Its geofence uses a country code only ("India" is far too coarse for the Nilgiris) and it classifies only the top detection by default. Useful as a **baseline** to beat |
| NatureLM-audio, TaxaBind | Interesting, but no evidence they beat Perch/BioCLIP here, and extra integration risk in 24 h (TaxaBind not updated since 2024) |
| Mahalanobis distance on image embeddings | A 2024 ViT OOD study found Mahalanobis-type scores degrade on CLIP-pretrained backbones, and BioCLIP is CLIP-initialised. Audio may still use relative Mahalanobis |
| Energy score as an extra OOD signal | Redundant next to kNN/prototype distance and calibrated scores (it survives inside QMF weighting, P11) |
| Grad-CAM | Awkward on ViTs and doesn't flow through Perch's waveform input; we use occlusion instead (P12) |
| ARL and the gradient-balancing family (OGM-GE, AGM, PMR, MMPareto, D&R, MLA, Predictive Dynamic Fusion) | All rescale encoder gradients during joint training on *paired* samples. Our data is unpaired and our encoders are frozen; none handles a missing modality at test time (P20) |

---

## P8. The pipeline, step by step

Three layers, every step scripted and re-runnable. **Bronze** = raw files exactly as downloaded plus a manifest. **Silver** = validated, normalised, de-duplicated. **Gold** = splits, embeddings and features.

| # | Step | What it does | Evidence / tool |
|---|---|---|---|
| 1 | Ingest + manifest | Every file gets a SHA-256 hash, source, licence, attribution and URL. The run config and seeds are hashed too | Reproducibility; licence tracking |
| 2 | Schema validation | Typed schemas (pandera): required fields, lat/lon in range, parseable timestamps, duration > 0, sample rate, licence present. Failures go to a **quarantine** table, never silently dropped | Requirement A |
| 3 | Name matching | Source name → GBIF species match → match type + accepted key. FUZZY, HIGHERRANK, SYNONYM, no-match, confidence < 90 and the known traps are flagged for a person; display keeps the eBird/IUCN name | P6 traps |
| 4 | De-duplication | Exact: SHA-256. Images: perceptual hash, Hamming distance ≤ 4. Audio and images: embedding cosine > 0.98. No near-duplicate may sit in both train and test | BirdCLEF 2024 1st and 4th place removed duplicates; NCM-Agreement de-duplicates splits with embeddings + HDBSCAN |
| 5 | Weak-label cleaning (audio) | Cut clips into 5 s chunks; keep a chunk only if Perch 2.0's top predictions include its primary or a secondary label; soft targets for secondary labels | BirdCLEF 2024 1st place: +0.012 from filtering with Google's classifier; Lasseck: the bird is most likely in the first 5 s |
| 6 | Label-noise audit | cleanlab `find_label_issues` on out-of-fold probabilities; MegaDetector re-checks WCS frames whose labels came from the sequence | Confident Learning (≥ 3.3% label errors across 10 benchmarks) |
| 7 | Quality features | Audio: estimated SNR, clipping ratio, rain/wind energy; PCEN spectrogram for display only. Images: Laplacian blur, brightness, IR flag, box coverage | These become q_m in the fusion (P11) |
| 8 | Grouped splits | Audio split by recordist; camera traps by location; plus the three-way species split (P9) | Prevents leakage via the same microphone or camera spot |
| 9 | Embedding store | Perch 2.0 (1,536-d) and BioCLIP 2 (768-d) as float16 `.npy`, memory-mapped, indexed in Parquet, queried with DuckDB | Re-running on organiser data takes ≈ 1 h |
| 10 | Data Health report | Missing values, duplicates, name issues, class imbalance, label issues, quarantined rows, Adaption before/after | Shown on the dashboard: requirement A made visible |

---

## P9. Species splits: how we fake "unknown species" honestly

**The idea.** To measure unknown-species detection we need species the system has truly never seen, with known true labels. So we hide some real species from all training.

**Why three groups, not two.** OpenOOD v1.5 found that "no single method consistently outperforms others", and Open-Insect (36–38 methods) agrees. So we must *choose* the open-set method and thresholds on some unknowns — but if we choose them on the test unknowns, that is leakage. Hence: **known** (train), **validation-unknown** (only for choosing the method and thresholds; never reported), **test-unknown** (sealed until the final numbers).

**Audio (v5: AnimalCLAP frogs/mammals/insects + InsectSet459).** Fixed seed 2026, deterministic. Full algorithm: `dataExtraction/04-names-and-splits.md` §2.

| Role | Count | Rule |
|---|---|---|
| Known | ≈ 30 | Class quotas ≈ 12 Amphibia, 10 Mammalia, 8 Insecta; ≥ 25 clips and ≥ 3 recordists; cap 40 clips each; split 60/20/20 **grouped by recordist**. Shared cross-modal species (Asian common toad, wild boar, muntjac, sambar, palm squirrel) first |
| Validation-unknown | 4 | 2 near + 2 far, non-Indian, genus-disjoint from the test unknowns |
| Test-unknown | 12 | 6 **near** + 6 **far**; reserved Indian/Western Ghats species with few clips (bush frogs *Raorchestes*, night frogs *Nyctibatrachus*, *Uperodon*, gecko calls) — so the demo's "discovery" is a real local animal |
| Auxiliary outliers | ≤ 80 | ≤ 60 BirdCLEF bird species + ≤ 20 non-target insects/frogs, minus every genus in either unknown set; 10 clips each; outlier exposure only |
| Probes | — | ESC-50 animals (frog, insects), crickets; chirping birds as non-target biological |
| Soundscapes | 150 | BirdCLEF Western Ghats: 120 for self-training and clustering; 30 held back for the demo |

*Rule across modalities:* one role per species (known, unknown or auxiliary in both audio and images). A known species gets a head class only where it has enough data (audio ≥ 25 clips, images ≥ 80); otherwise it is "image-only known" and its few clips become Discovery Loop few-shot demos. *Why genus-disjoint auxiliaries:* Open-Insect found extra "outlier" training data helps only if it is diverse and excludes every genus in the open set; otherwise it teaches the model the unknowns. *Why near and far reported separately:* near unknowns ("sounds like a relative") are much harder; mixing them hides the real difficulty.

**Images.**

| Role | Species (source, cap) |
|---|---|
| Known — mammals (12) | Sambar, wild boar, Indian muntjac, Asian elephant, tiger, Asian palm civet (WCS, 150 each) + Nilgiri tahr, Nilgiri langur, Indian giant squirrel, gaur, bonnet macaque, palm squirrel (iNaturalist, 120 each, `domain=photo`) |
| Known — reptiles (6, v5) | Bengal monitor (+ SWG trap frames), oriental garden lizard, Indian rat snake, spectacled cobra, Russell's viper, keeled grass skink (iNaturalist, 120 each) |
| Known — amphibians (4, v5) | Asian common toad, Indian bullfrog, common tree frog, Indian skipper frog (iNaturalist, 120 each) |
| Validation-unknown (4) | *Hystrix brachyura*, *Capricornis sumatraensis* (WCS/SWG); *Thamnophis*, *Ambystoma* (Small Animals) — absent from the Western Ghats and genus-disjoint from the test unknowns (100 each) |
| Test-unknown (8) | Near: leopard (*Panthera*), leopard cat (Felidae), small Indian civet (Viverridae), Western Ghats flying lizard (Agamidae), Malabar gliding frog (Rhacophoridae). Far: dhole (Canidae), Indian rock python (Pythonidae), night frogs *Nyctibatrachus* (endemic family) — up to 100 each |
| Herp trap-domain test (v5) | 300 skink, snake, frog and toad frames from real US small-animal traps, genus-disjoint from the unknowns |
| Noise | 300 empty frames + 300 night/low-quality frames; frames MegaDetector flags as mislabelled |

All image splits are grouped by **camera location**; at most 2 frames per trap sequence (near-duplicates). Every test image is also degraded at 3 severity levels (IR greyscale, motion blur, occlusion, low resolution, JPEG artefacts) for the robustness curves.

**After 10 minutes of team sign-off the splits are frozen** and their hash is recorded; changing them means re-downloading the changed files.

---

## P10. Training recipe

| # | Step | How | Evidence |
|---|---|---|---|
| 1 | Frozen encoders | Perch 2.0 on 5 s windows with a 2.5 s hop; MegaDetector → crops → BioCLIP 2 | P7 |
| 2 | Heads | Multi-label logistic head + prototype (class-mean) head; class-balanced weights. Trains in minutes, so it is redone on organiser data | Perch 2.0 paper: prototype probes do best on detection |
| 3 | **Self-training** (the self-supervised requirement) | Two rounds: the head ensemble soft-labels the 120 soundscapes; keep a window only if calibrated-confident **and** in-distribution by the open-set score; mix pseudo-labelled windows in at 25–45% | Lasseck (BirdCLEF 2024 2nd place): single-model private AUC **59.27 → 66.12 → 67.45** (+8.2 points); 1st place +0.024; weak filtering amplifies teacher errors |
| 4 | Outlier exposure | An extra "other" target trained on the genus-disjoint auxiliary species | Open-Insect |
| 5 | Calibration | Audio: global temperature, then **per-class Platt** where a class has ≥ 5 validation positives. Images: **temperature scaling**; average logits over a trap sequence when sequences exist | Bird-classifier calibration study (2025): Perch v2 is slightly under-confident and per-class Platt works best (reported). Dussert et al.: camera-trap models are over-confident (T > 1); temperature scaling cuts ECE by 38% on average; sequence averaging is best calibrated (reported) |
| 6 | Open-set score | Candidates: calibrated max-softmax, cosine kNN, relative Mahalanobis (audio only), NCM-Agreement. Pick per modality on validation-unknowns; set the bucket thresholds there | OpenOOD v1.5; Open-Insect; NCM-Agreement; ViT OOD study |
| 7 | Noise gate | Logistic regression on embeddings + quality features: biological vs ESC-50 abiotic/human (folds 1–4). **Retrained first on the organisers' noise recordings** at 12:00 (they match their hardware) | ESC-50 fold design |
| 8 | Discovery clustering | Semi-supervised k-means (known centroids fixed; k chosen by Brent search on held-out known accuracy) on unknown-bucket embeddings, after projecting out the noise subspace. HDBSCAN as comparison; keep whichever scores higher ACC(New) | GCD (Vaze et al., CVPR 2022); Kather: UMAP raises AMI 0.418 → 0.476 |
| 9 | Evidential fusion | P11 | TMC (ICLR 2021); QMF (ICML 2023) |
| 10 | Explanations | P12 | — |
| 11 | Taxonomy placement + traits | One-hour A/B: AnimalCLAP vs BioLingual on family/genus prompts only (never species names), scored on validation-unknowns. The winner scores each unknown cluster against Western Ghats family and genus prompts, and predicts traits with a linear probe on `species_traits.csv` | P20 |

**Overlapping calls (requirement B)** are handled by multi-label outputs per 5 s window (trained with mixed clips: a frog and an insect chorus, or a frog over birdsong, are combined at random gains — v5), so a frog and a cricket in one window give two tags; the soundscape explorer in the dashboard shows them in separate lanes. **Several animals in one frame** are handled by MegaDetector's per-animal boxes, each classified separately.

---

## P11. Fusion and the four buckets (with a worked example)

**The problem fusion must solve (requirement C):** combine audio, image and tabular evidence; stay reliable when one is missing; resolve conflicts; never let a bad photo outvote a clear call.

**Why not simple averaging or concatenation:** concatenating features breaks when a modality is missing; a fixed average lets a blurred photo count as much as a clean call; and neither tells you *how much* the sources disagree.

**Our rule = evidential fusion (TMC) × reliability (QMF) × data quality.**

1. **Weight each modality** by how much to trust it right now:
   `w_m = clip( q_m · (1 − λ · Ũ_m), 0, 1 )`, and `w_m = 0` if the modality is missing.
   - `q_m` = data quality in 0–1 (SNR for audio; blur, brightness and box coverage for images).
   - `Ũ_m` = the modality's normalised **energy uncertainty** (QMF): `E = −logsumexp(logits)`, scaled to 0–1 using the 5th–95th percentile on validation data.
   - `λ` = the only fitted parameter, fitted on SmartWilds and simulated pairs.
   - QMF (ICML 2023) proves dynamic weights beat static fusion when they fall as each modality's error rises — "trust audio more when audio is better", with a proof.
2. **Turn each modality's calibrated output into Dirichlet evidence** and scale it: `ẽ_k = w_m · e_k`. Then `α_k = ẽ_k + 1`, `S = Σ α_k`, belief `b_k = ẽ_k / S`, uncertainty `u = K / S` (K classes). Beliefs plus uncertainty sum to 1. A missing modality has `w = 0`, so `b = 0, u = 1` — a "vacuous" opinion that changes nothing when combined. **That is how a missing modality drops out without breaking anything.**
3. **Combine two opinions with Dempster's rule** (as in TMC, ICLR 2021):
   - conflict `C = Σ_{i≠j} b1_i · b2_j` (how much the two disagree)
   - `b_k = (b1_k·b2_k + b1_k·u2 + b2_k·u1) / (1 − C)`, `u = u1·u2 / (1 − C)`
4. **The location prior is applied after fusion and only adds flags** — it never changes the bucket (P12).

**Worked example** (3 species A, B, C; audio clearly says A; the camera says B):
- Audio evidence `[8, 1, 1]`, quality good (`w_a = 1.0`) → beliefs `[0.615, 0.077, 0.077]`, `u = 0.231`.
- Image evidence `[0, 6, 0]`.

| Image condition | Image weight | Image opinion | Conflict C | Fused beliefs (A, B, C), u | Outcome |
|---|---|---|---|---|---|
| Sharp photo | 1.0 | b = [0, 0.667, 0], u = 0.333 | **0.462** | [0.381, 0.429, 0.048], u = 0.143 | High conflict between two confident sensors → **Ambiguous** (with a possible co-occurrence hint: two different animals) |
| Blurred photo | 0.25 | b = [0, 0.333, 0], u = 0.667 | **0.231** | [0.533, 0.200, 0.067], u = 0.200 | The weak photo can't outvote the clear call → A wins (p ≈ 0.60) — "resolved via audio" |
| No photo | 0 | b = 0, u = 1 (vacuous) | **0** | [0.615, 0.077, 0.077], u = 0.231 | Identical to audio alone — the missing camera simply drops out |

(Values computed exactly; each fused row plus u sums to 1. With an illustrative conflict threshold of 0.35, the first case is Ambiguous and the second is not; the real thresholds are set on validation data.)

**Fused novelty and noise.** Novelty = weight-averaged open-set score over present modalities. Noise probability = the *minimum* over present modalities (an observation is noise only if every present sensor says noise — one clear call rescues a frame full of rain).

**The bucket decision, in order:**

| # | Condition | Bucket | Reason shown |
|---|---|---|---|
| 1 | Nothing present, or every present modality has quality < 0.15 | Ambiguous | Low quality (+ what would resolve it: a second sensor, a clearer photo, a longer recording) |
| 2 | Noise probability ≥ τ_noise | Noise / false trigger | Noise |
| 3 | Novelty ≥ τ_novel | **Unfamiliar biological** | Novel (+ closest known species, its similarity and the threshold) |
| 4 | Conflict ≥ τ_conflict | Ambiguous | Conflict (+ co-occurrence hint if both sensors were individually confident about different species) |
| 5 | Uncertainty u ≥ τ_uncertainty | Ambiguous | High uncertainty |
| 6 | Top-1 minus top-2 probability < τ_margin | Ambiguous | Low margin |
| 7 | Otherwise | **Known species** | Confident |

This is the teammate's two-axis idea in rule form: B (is it biological?) is rule 2, K (is it similar to a known species?) is rule 3, and rules 4–6 send everything uncertain to Ambiguous instead of forcing a label. The dashboard re-runs the same maths in the browser for its "what-if" demo (switch the camera off, blur the photo, watch the decision change) — a unit test checks the browser and Python give identical answers.

**Taxonomy-space corroboration (new in v4).** BioCLIP 2 (images) and AnimalCLAP/BioLingual (audio) both embed taxonomy text. So unpaired audio and image evidence can agree at family or genus level even for a species neither model knows ("both say Felidae"). That agreement adds cross-modal support in the priority score.

---

## P12. Discovery, ecology, priority and explanations

**Discovering recurring unknowns (requirement D).**
- Embeddings of everything in the Unfamiliar bucket are clustered with semi-supervised k-means (GCD protocol), HDBSCAN as comparison.
- **Noise-subspace projection** (from the teammate's research): take the top-k principal components U of the environmental-noise embeddings and remove them, `z_clean = z − U Uᵀ z`, so clusters group by the animal rather than shared rain or wind. Five lines of code; kept **only if it raises clustering AMI** (k = 3, 5, 10 tested — too large a k can strip out real biological signal).
- **Per-cluster biological purity** (also from the teammate): silhouette + distance from the noise subspace + recurrence across sites and days. Clusters close to noise are labelled "artefact?".
- **Taxonomy placement:** each cluster gets a likely family/genus and traits from the AnimalCLAP/BioLingual head.

**Ecological plausibility (requirements C and F).**
- P(species | location, month, elevation): GBIF record density per class (mammals, reptiles, amphibians, insects) plus DEM elevation envelopes (v5; SINR as a stretch). Herp and insect records are sparse, so their priors are shown with wide uncertainty.
- Produces **flags only**: out of elevation range, out of season, no nearby records. The flag lowers nothing and vetoes nothing — a "range anomaly" is reported as a finding, because range expansions are exactly the unusual observations the brief wants surfaced.

**Scientific priority score (requirement F).**

`S = P_bio × [ 0.25·Novelty + 0.20·Recurrence + 0.15·(1 − P_eco) + 0.15·R_threat + 0.15·CrossModal + 0.10·Clarity ]`

| Term | Meaning |
|---|---|
| P_bio | Soft probability from the noise gate (never a hard 0/1 gate; alerts hidden below 0.2) |
| Novelty | Open-set score, rank-normalised to 0–1 |
| Recurrence | Cluster size × number of distinct sites/days, rank-normalised — a fluke scores low, a call that returns on three nights scores high |
| 1 − P_eco | How ecologically surprising the observation is |
| R_threat | IUCN: CR 1.0 · EN 0.8 · DD 0.9 · NE 0.7 · VU 0.5 · NT 0.3 · LC 0.1. For an unknown: the highest value among the region's shortlist of candidate species (in the registry, not in training) |
| CrossModal | 1 if another modality agrees (including at family level), 0.5 if absent, 0 if it conflicts |
| Clarity | SNR (audio) or image quality |

The weights are defaults; the Scientist Inbox shows each component and lets the scientist adjust them with sliders. (The teammate proposed fixed weights 0.30/0.25/0.20/0.15/0.10; sliders answer the judge's question "why 0.30?".)

**Explanations (requirement F).**
- **Nearest known references:** the 3 closest known clips or photos, playable, with similarity.
- **Occlusion maps:** mask time-frequency patches of the spectrogram, re-run Perch, keep the patches that change the score most → highlighted region, and via inverse STFT a **playable isolated call** ("hear what the model heard"). Computed for ~10 demo clips and cached. Same occlusion idea for images (Grad-CAM doesn't work through Perch's waveform input and is awkward on ViTs).
- **Feature deltas** (from the teammate): "closest known relative X, similarity 0.41 — peak frequency +1.8 kHz, active two hours earlier". Needs the handcrafted acoustic features (MFCC, spectral centroid, peak frequency), which also join the organisers' acoustic feature tables as a third modality.
- **Decision text:** the bucket, the one-line reason, the weights and the conflict in plain words; for Ambiguous, what would resolve it.
- **Adaption-written explanation** in English and Tamil, generated from the structured evidence and **checked against it** (every species, number and place in the text must appear in the input), cached so a slow API never breaks the demo.

---

## P13. Evaluation protocol

| Question | Metric(s) | Test set |
|---|---|---|
| Known-species accuracy | Macro-F1, top-1, cmAP (audio multi-label), per-class recall (shows imbalance) | Known test splits |
| Unknown detection | AUROC, FPR@95TPR, OSCR, open-set macro-F1, **false-known rate**; near and far reported separately | Test-unknowns (never seen while tuning) |
| Noise handling | Precision/recall of the Noise bucket; % of out-of-taxon probes sent to "Unfamiliar biological" (they must not be called noise) | ESC-50 fold 5; WCS empty frames; probes |
| Robustness | All of the above vs SNR 20/10/5/0 dB and image severity 1–3 | Fixed-seed mixes |
| Missing modality | Fused vs single-modality accuracy; Ambiguous rate | Simulated pairs (labelled) + SmartWilds |
| Fusion ablation | Accuracy, ECE, Ambiguous rate for static average vs QMF-weighted vs TMC vs TMC + QMF, each with and without each modality | SmartWilds + simulated pairs |
| Taxonomy placement | Family top-1/top-3, genus top-1 for unknown clusters | Validation-unknowns (model choice); test-unknowns (report only) |
| Discovery quality | GCD accuracy (All / Old / New), AMI, per-cluster biological purity | Unknown bucket vs true hidden labels |
| Uncertainty quality | ECE, reliability diagram | Known test splits |
| Data cleaning | Duplicates removed, names resolved, label issues found and confirmed, Adaption quality before/after | GBIF registry, AnimalCLAP/InsectSet, WCS |

**Ablations for the slides:** pseudo-labels on/off · chunk filter on/off · outlier exposure on/off · noise-subspace projection on/off · location prior on/off · GCD vs HDBSCAN · QMF weighting on/off · AnimalCLAP placement vs nearest-known-species family.

**Simulated pairs** (v5: a frog or mammal clip matched to a camera frame or photo of the **same species** — e.g. Asian common toad, wild boar, muntjac, sambar, palm squirrel — by species, site and season) are always labelled "simulated" in the app and slides. SmartWilds is the only real paired data.

**Leakage caveat (we say this on the slides).** Perch 2.0, BioCLIP 2, AnimalCLAP and BioLingual were pretrained on iNaturalist and Xeno-canto data that may include our hidden species. So "unknown" means **unknown to our trained heads**, not necessarily to the encoders. Open-Insect reports results separately for species excluded from BioCLIP's training for the same reason.

---

## P14. The sponsor: Adaption

**What Adaption is (from its docs, docs.adaptionlabs.ai):** tools for **text and tabular** data only — no audio, no images.
- **Invent:** generates a synthetic dataset from a prompt and/or seed examples. Rows per request are capped by plan: **Free 5k, Builder 50k, Enterprise 500k**. `estimate=True` prices a job before running it.
- **Adaptive Data:** scores and improves the quality of an existing dataset (we get a before/after report).
- **AutoScientist:** fine-tunes small language models (SFT/DPO) on such data.
- **Localisation:** translation, including Tamil (confirm on first use).

**How we use it — honestly, where it is strong (the reasoning and data-quality layer):**
1. **Explanation corpus** (1,000 pairs): structured evidence for one observation (bucket, scores, weights, conflict, ecology flags, taxonomy) → a short, grounded field-scientist explanation plus a follow-up suggestion.
2. **Preference pairs** (500): a grounded explanation vs a flawed one that overclaims ("definitely a new species!") or invents a fact. Teaches humility about uncertainty — a judging criterion — and tests our grounding check; optional small preference-tuning run with AutoScientist if time allows.
3. **Adaptive Data on the raw GBIF table** (50k-row sample): before/after quality scores on the Data Health page — requirement A, visibly.
4. **Tamil** for explanations and key UI labels, for local forest staff. Small, Ooty-specific, memorable.
5. **Every output cached locally**, every row labelled synthetic, every species fact checked against GBIF/IUCN.

`estimate=True` runs first, in hour 0, with small batches, to confirm credits and speed. We did not find a public page confirming Adaption credits for this event — the API key and credits come from the organisers.

---

## P15. Organiser data at 12:00

The organisers' dataset becomes the **primary data**; our public data becomes the reference bank, extra training data and the benchmark. Everything is built so their data needs **new column mappings, not new code**: frozen encoders, config-driven adapters, an automatic profiler.

| Category in the brief | What we do with it |
|---|---|
| Wildlife acoustic recordings | Manifest → resample to 32 kHz mono → 5 s windows (2.5 s hop) → Perch 2.0 embeddings |
| Camera-trap imagery | MegaDetector → crops → BioCLIP 2; quality features; sequences from timestamps (10 s gap rule) |
| Acoustic signal features (table) | Third modality: a LightGBM head → evidence for fusion (the only acoustic evidence when no audio exists) |
| Environmental noise recordings | **Retrain the noise gate first** — it matches their recording hardware |
| Species reference / taxonomy | Name-matching pass; unmatched names go to Data Health |
| Ecological metadata | Join on site/time; fill elevation from the DEM; location prior |

**Two-hour time box:** copy read-only with hashes (10 min) → inventory (15 min) → profile: missing values, duplicates, label mismatches, imbalance (25 min) → column mappings and small adapters (30 min) → names and checks (20 min) → embeddings, retrain heads, recalibrate, re-pick thresholds on validation-unknowns (from ~13:40). If their data has no unknowns, we create them with the P9 rules.

---

## P16. Hardware and compute

- **RTX 5050 laptop GPU, 8 GB VRAM (Blackwell).** Needs NVIDIA driver ≥ 570 and a **CUDA 12.8 (cu128) PyTorch build** — older cu121/cu124 builds don't support Blackwell.
- **8 GB is enough:** every encoder runs frozen in fp16 for inference only; heads train on cached embeddings in minutes. Peak VRAM per model is measured in a smoke test (target < 7 GB, leaving room for the live API).
- **Perch 2.0 can run as ONNX on CPU** (≈ 4× faster than TensorFlow), so audio embedding doesn't block the GPU.
- **Fallback:** a Kaggle notebook (free GPU after phone verification) with BirdCLEF already mounted — download only embeddings.
- **Disk:** ≥ 20 GB free (data ≈ 4.3 GB, weights ≈ 4 GB, CUDA Python environment ≈ 6 GB, headroom). Pre-download at home and bring data on an SSD if the venue Wi-Fi is slow.

---

## P17. Plan, roles and timeline

**Roles (4 people):** A = data and evaluation · B = audio · C = vision and fusion · D = Adaption and dashboard (frontend lead, FE-1). A second person joins the frontend (FE-2: API layer, cluster map, evaluation page, live analysis). Both frontend people work through AI coding agents, which widens what the frontend can deliver.

**Before the clock starts:** Kaggle accounts with BirdCLEF 2024 rules accepted; GBIF account; Adaption key and credit balance; Hugging Face read tokens; RTX 5050 driver + PyTorch cu128 check; ask the organisers whether pre-downloading public data is allowed.

**Extraction (≈ 2–2.5 h, steps E0–E12, fully specified in `dataExtraction/`):** doctor check → submit the GBIF job first (it runs asynchronously) → metadata → names and splits → **10-minute team sign-off** → audio, images, SmartWilds, IUCN, DEM, model weights, Adaption in parallel → acceptance checks → Data Health v0.

**The 24 hours:**

| Window | Work |
|---|---|
| Start → 12:00 | Build on our data: adapters, profiler and evaluation harness **first**; embeddings, heads, open-set scores, noise gate, fusion; dashboard on mock data (contract agreed in hour 1) |
| 12:00 → 14:00 | Everyone on the organiser data (P15) |
| 14:00 → H15 | Clustering, priority score, explanations; real data into the dashboard |
| H15 → H18 | Extra demo features: what-if fusion, compare mode, feedback loop; pick the hero observations |
| H19 | **Feature freeze**; then bug fixes, snapshot build, backup demo video |
| Last hours | Slides, README, publish the benchmark manifests; buffer |

**Demo story ("a strange call at dawn"):** an unfamiliar call → Unfamiliar bucket with its closest known species and why it isn't a match → the isolated call you can hear → it joins a recurring cluster across three nights → taxonomy placement ("likely Muscicapidae") → top of the scientist inbox with the score breakdown → what-if: remove the camera and watch the fusion adapt → the numbers that prove it works on hidden species → the explanation in Tamil.

**Dashboard (detailed in `frontendDocs/`):** React + TypeScript, offline-first. Screens: Overview, Triage feed, **Evidence board** (spectrogram with regions, waveform, raw ↔ isolated audio, photo with boxes, decision card, per-modality weights, conflict meter, ecology card, taxonomy, references, EN/Tamil explanation), **Discovery** (embedding map, clusters, "listen to the cluster"), Scientist inbox, Soundscape explorer (overlapping calls), Live analysis (drop a file, watch each stage on the GPU), Trust (metrics + a threshold slider that recomputes them), Data health, Ecology. A snapshot build runs the whole story with no backend.

**Cut order if behind:** extra demo features first; then the Ecology page; then the Data health and Trust pages (numbers move to slides). Never cut: the hidden-species evaluation, clustering quality numbers, cached explanations.

---

## P18. Fact-check of Gemini's critique

A teammate ran the first plan past Gemini. Each claim was checked against the sources.

| Gemini said | Verdict | Evidence / what we did |
|---|---|---|
| The plan matches the PS; core angle is "winning-tier" | Agree | The angle (4 buckets, ecology check, measured unknown detection) never changed |
| Scope too big: too many models, too much maths, 12+ datasets, a 6-tab app | **Agree** | Cut to one encoder per modality (Perch 2.0; MegaDetector + BioCLIP 2), ~5 core datasets at the time, 3 core views. (Later, with two AI-assisted frontend people, the dashboard grew again — but every extra screen is optional and cut first) |
| BirdCLEF 2024 = Western Ghats, ~180 species, unlabelled soundscapes | Correct | 24,459 clips, 182 species, 8,444 soundscapes (BirdCLEF 2024 papers) |
| BirdCLEF 2025 is from Colombia | Correct | Dropped |
| BioCLIP 2 and SpeciesNet are real and useful | Partly | BioCLIP 2 adopted. SpeciesNet's geofence works by **country code only** — too coarse for the Nilgiris — so it is only a baseline; the BirdNET Geomodel works at (lat, lon, week) |
| Adaption is text/tabular only | Correct | Our use is built around that (P14) |
| "Free plan caps Invent at 5,000 rows" is unverified | **Wrong** | Adaption's own Invent docs list Free 5k, Builder 50k, Enterprise 500k rows per request |
| Drop energy scores; keep kNN + Mahalanobis + calibrated threshold | Mostly agree | Energy dropped as a separate score (it lives on inside QMF weighting). Mahalanobis kept for audio only — it degrades on CLIP-pretrained image backbones. The final method is chosen on validation-unknowns |
| Use 5 datasets: BirdCLEF 2024, ESC-50, Xeno-canto subset, iWildCam/iNat, IUCN CSV | Changed | Xeno-canto now needs a personal API key and BirdCLEF clips already are Xeno-canto; WCS replaced iWildCam (real Asian camera traps); IUCN via the GBIF API instead of a CSV export (needs an account, redistribution restricted) |
| Start Adaption early with 500–1,000 rows and `estimate=True`; cache explanations | Agree | Adopted |
| Plan for the hours actually left | Agree | The event was then postponed to 19–20 Dec; plan rebuilt for a full 24 h |
| The Godot reminder is unrelated | Fair | It came from saved notes, not this task |

**What Gemini missed:** (1) `bioacoustics-model-zoo` ships Perch 2.0 as ONNX on CPU with a one-line embed and also the BirdNET Geomodel; (2) SmartWilds, the only real paired audio + camera dataset; (3) the evidence that self-supervised audio encoders cluster worse than Perch (Kather et al.), which is why SimCLR/BEATs were dropped as main encoders.

---

## P19. Review of the teammate's research (requirements A–F)

A teammate wrote detailed notes for every requirement plus dataset notes. Verdict: **strong — about 70% adopted, some adjusted, five items left out.** The biggest change since their notes is the 12:00 organiser release, which forces frozen encoders, swappable adapters and an automatic profiler.

**Adopted as proposed**

| Idea | Why |
|---|---|
| **Data Health & Audit panel** | Cheap; judges see requirement A immediately; the profiler produces it |
| **Species-name normalisation** against the provided taxonomy table | Messy names are guaranteed; rapidfuzz for typos, the GBIF species match for synonyms |
| **Image quality scores** (Laplacian blur, brightness/IR, box coverage) | Exactly the quality q_m the fusion needs |
| **Bio-vs-noise gate trained on the organisers' noise recordings** | The brief promises noise recordings; better than treating noise as just another class |
| **Fusion cases: audio rescue, multi-species co-occurrence, range anomaly** | The co-occurrence case is the best idea in the notes — it turns a conflict into an ecological finding. One rule added: the location prior **flags, never vetoes** |
| **Two axes B × K for the four buckets** | Same logic as ours, much easier to explain on one slide (P11) |
| **Noise-subspace projection** `z − U Uᵀ z` | Principled and tiny; kept only if it raises clustering AMI (P12) |
| **Biological purity score per cluster** | Directly answers "quality of biological pattern clustering" |
| **Nearest-known counterfactual** ("closest relative X, +1.8 kHz, nocturnal") | The most scientific-sounding explanation; needs the handcrafted features |

**Adopted with changes**

| Idea | Change | Why |
|---|---|---|
| PCEN noise suppression | Display spectrograms and SNR estimates only; never feed PCEN audio to Perch | Perch was trained on its own log-mel input; PCEN would shift it and quietly hurt accuracy |
| Handcrafted features (MFCC, centroid, entropy, dominant frequency) | Supporting role | Perch embeddings win at recognition; the features join the organisers' acoustic tables (third modality) and power the "+1.8 kHz" explanations |
| Quality-weighted average fusion (w = q · c) | Kept the idea, upgraded the maths: first to weighted log-linear pooling, then (v4) to evidential TMC fusion with QMF reliability × quality weights | Keeps their quality weights and missing-modality behaviour, and adds a measured conflict |
| Overlapping 3–5 s windows | 5 s windows, 2.5 s hop | Perch expects 5 s at 32 kHz |
| Focal / class-balanced loss | Balanced class weights + prototype heads | We train small heads on frozen embeddings, not deep networks |
| Fixed priority weights (0.30/0.25/0.20/0.15/0.10) | Defaults + sliders, rank-normalised components | Fixed weights are arbitrary; sliders answer "why 0.30?" |
| Playable masked audio via XAI masks | Occlusion in the STFT domain → inverse STFT → re-run Perch; ~10 demo clips, cached | Gradient methods don't flow back through Perch's waveform input; occlusion works with any model |
| BirdCLEF subset of 30–50 species | 40 known + 16 unknown + ≤ 60 auxiliary under the three-way split | More species makes the open-set test realistic; cost is embedding, not species count |

**Left out**

| Idea | Why not |
|---|---|
| NMF / frequency-band splitting for overlapping calls | Unreliable to build in 24 h, and band-splitting breaks Perch's input; multi-label windows trained with secondary labels already handle overlap |
| DINOv2 | A second image encoder for little gain; BioCLIP 2 is species-trained and gives the taxonomy fallback |
| Grad-CAM | Awkward on ViTs; occlusion + MegaDetector boxes + nearest references instead |
| Energy OOD score | Redundant next to distance-based and calibrated scores |
| CLAP / Audio-MAE / BYOL as the audio encoder | Self-supervised audio encoders cluster worse than Perch (Kather et al.); self-training covers the SSL requirement |

**Corrections to their dataset notes:** (1) ESC-50 — removing animal classes 0–9 isn't enough; crickets and chirping birds are biological too. (2) Some numbers didn't match the sources ("tens of GB" for BirdCLEF; "101 GB / 311 recordings" for SmartWilds — Hugging Face lists 317 audio files, 6.3 GB, and 20,023 camera files). The rest checked out: GBIF downloads are tab-separated, iNaturalist photos are too clean, SmartWilds is best framed as validation data.

---

## P20. Review of the friend's model research (ARL, AnimalCLAP, SmartWilds)

A friend's handwritten notes covered multimodal learning, ARL ("adaptive representation learning"), SmartWilds and AnimalCLAP. Both papers were read in full on arXiv, and releases were checked live on Hugging Face and GitHub.

| From the notes | Verdict | Why | What we do instead |
|---|---|---|---|
| **ARL** — modality-uncertainty gradient reweighting | **Drop (keep the idea)** | Needs paired audio + video samples trained end to end; our data is unpaired and our encoders are frozen; no missing-modality handling | Reliability weighting at inference inside evidential fusion (QMF + TMC) |
| **"Adaptive representation learning"** | **Rename** | An umbrella term, not one method; the useful part (adapting to the target data) was already planned | "Target-domain self-training": pseudo-labels on Western Ghats soundscapes |
| **SmartWilds** | **Adopt (validation)** | The only real synchronised audio + camera dataset, CC0 | Fit and test the fusion; not for species training |
| **AnimalCLAP** | **Adopt (extra head)** | Weights released (MIT); far better than CLAP on unseen species; names family/genus and predicts traits | Taxonomy-and-traits head next to Perch, after a one-hour A/B against BioLingual |

**ARL in detail.** Paper: "Improving Multimodal Learning via Imbalanced Learning" (Wei, Luo & Luo, arXiv 2507.10203; code `shicaiwei123/ICCV2025-ARL`). The acronym is *Asymmetric* Representation Learning, not "Adaptive" (and not ARM, a different AAAI 2025 method). How it works: for each modality, predict with the other modality zeroed out; the entropy of that prediction stands in for the modality's uncertainty; combined with each modality's confidence in the true class, this gives one coefficient per modality that rescales the gradient its encoder receives (with a residual term), plus per-modality losses. Reported (ResNet-18, concatenation fusion): CREMA-D 76.61 vs 58.83 for plain concatenation (73.52 best baseline); Kinetics-Sounds 74.28 vs 69.62; AVE 72.89 vs 70.92 (the paper's text and tables disagree on some gains).

| What ARL assumes | Our situation |
|---|---|
| Every training sample has audio, video and one label together | BirdCLEF audio and WCS frames come from different events; SmartWilds is paired but barely labelled |
| Encoders trained end to end; ARL rescales their gradients | Perch 2.0 and BioCLIP 2 stay frozen — no gradients to rescale |
| Both modalities present at test time | Requirement C demands reliability when a modality is missing |
| Uncertainty = single-pass entropy ("computationally efficient yet may be imperfect") | Open-set decisions need calibrated scores |
| Emotion, event and action benchmarks | No ecological, noisy-field or open-set evaluation |

The same objection rules out the whole gradient-balancing family (OGM-GE, AGM, PMR, MMPareto, D&R, MLA, Predictive Dynamic Fusion). A warning from ARL's own table: on AVE, OGM-GE, AGM and PMR scored *below* plain concatenation — forcing balance can hurt the stronger modality. Our design avoids the problem ARL fixes: each modality has its own head trained alone, so neither can starve the other.

**What replaces it:** QMF (ICML 2023, arXiv 2306.02050, code `QingyangZhang/QMF`) — weights fall as energy uncertainty rises, provably better than static fusion — combined with TMC (ICLR 2021, arXiv 2102.02051). That is the fusion rule in P11.

**AnimalCLAP in detail.** "AnimalCLAP: Taxonomy-aware language-audio pretraining for species recognition and trait inference" (Shinoda et al., ICASSP 2026, arXiv 2603.22053).
- *Data:* about 700k recordings (4,225 h), 6,823 species, 2,152 genera, from iNaturalist and Xeno-canto (CC licences only); 300 rare test species (< 15 recordings each).
- *Model:* CLAP (HTS-AT audio + RoBERTa text, base `laion/clap-htsat-unfused`) plus MLP heads; taxonomy enters through text prompts "class → order → family → genus → species"; 48 kHz audio, 10 s clips.
- *Results:* unseen species top-1 27.6 / top-5 53.5 vs CLAP 1.61 / 5.19; trait F1 e.g. activity pattern 83.7 vs 28.4 (reported).
- *Released (checked live):* weights `risashinoda/animalclap` (MIT, 619 MB); code `dahlian00/AnimalCLAP` (no licence file); dataset `risashinoda/animalclap-dataset` with `species_traits.csv` (metadata CSV 46,133 rows, all iNaturalist, 77% birds, mostly CC-BY-NC).
- *Caveats:* compared only against general CLAP (not BioLingual, Perch or NatureLM); very new code; 48 kHz / 10 s inputs vs our 32 kHz / 5 s windows (resample, join two windows).
- *Why add it:* requirement E asks us to *place* unfamiliar observations, not only flag them. It adds taxonomy placement, traits (answering "insights beyond conventional classification") and taxonomy-space corroboration with BioCLIP 2.

**The one-hour A/B test (AnimalCLAP vs BioLingual):**

| Time | Step |
|---|---|
| 0–15 min | Load both. BioLingual: `pipeline("zero-shot-audio-classification", model="davidrrobinson/BioLingual")`. AnimalCLAP: the repo's inference script with `animalclap_epoch020.pth`; resample to 48 kHz, join two 5 s windows into 10 s |
| 15–40 min | 20 clips × (40 known + 4 validation-unknown species). Prompts use family names only (and the class → order → family string for AnimalCLAP), then genus names within the top family. Never species names; test-unknowns stay sealed |
| 40–55 min | Family top-1 and top-3, genus top-1, seconds per clip; validation-unknowns reported separately |
| 55–60 min | Keep the higher family top-1 on validation-unknowns; on a tie keep BioLingual (simpler to integrate); record the result in Data Health |

**Overall:** strong instincts — the notes asked exactly the right questions (which modality to trust, how to handle never-seen species, how to use taxonomy), and both papers are real, recent and summarised correctly.

---

## P21. Similar projects and prior work

Nothing public combines **audio + camera fusion, open-set recognition, clustering of unknowns and a scientist-facing dashboard**. That gap is our room to stand out.

| Project | What it does | Gap we fill |
|---|---|---|
| **Cross-Modal Corroboration** (CVPR 2026 workshop, arXiv 2606.21613; code `Imageomics/milu-deer-bioacoustics`) | On SmartWilds: YOLOv8 + BioCLIP 2 for images, YAMNet + XGBoost for audio; hourly activity agreement between modalities as an annotation-free reliability check, for one species (Milu deer) | Single species, no open-set handling: a similar animal would be mislabelled. We add unknown species, many species and evidential fusion |
| **NCM-Agreement** (arXiv 2510.17338; code `Applied-Representation-Learning-Lab/OSR`) | Open-set recognition with frozen BioCLIP 2 on LILA camera traps; AUROC 93.41 / 95.35 | Images only; we reuse it as an open-set score candidate |
| **Open-Insect** (NeurIPS 2025; code `RolnickLab/Open-Insect`) | Benchmark of 36–38 open-set methods with foundation models; local vs non-local unknowns | Our split design (genus-disjoint auxiliaries, near/far) follows it |
| **ear-team/darksound** | Clusters unlabelled bird sounds with HDBSCAN to find potential unknown species | Audio only; no fusion, no measured open-set evaluation |
| **Schematic_ITS** (`AiRizzqi/Schematic_ITS`, Dec 2026) | An open-set birdsong competition: 3 species + "Unknown", macro-F1 | Same evaluation idea; we do it at 182 species with near/far unknowns |
| **TaxaBind** (WACV 2025) | One embedding for image, audio, location and satellite | Not updated since 2024; integration risk |
| **Scout** (arXiv 2609.22897) | Open-world species recognition on edge devices; BioCLIP 2 zero-shot 64–85% on deployments; edge models get 0% on novel species without open-world handling | Confirms the need for explicit unknown handling |
| BirdCLEF 2024 top solutions (1st-place write-up; repos `jfpuget/birdclef-2024` (3rd place) and `arpoyda/BirdCLEF_2024`; Lasseck's 2nd-place paper) | Pseudo-labelling and distillation on soundscapes, duplicate removal, weak-label chunk filtering | Closed-set competition; we reuse their training recipe |
| Allen-Ankins et al. 2025; Kalantari et al. | Open-set bird recognition by distance between embeddings (BirdNET embeddings; kernel Mahalanobis on avian notes) | Supports distance-on-embeddings as an open-set score |
| Agile modeling (arXiv 2505.03071) | Fast custom bioacoustic classifiers on embeddings | Supports "frozen embeddings + small heads" |

---

## P22. Open questions and things still to verify

Checked automatically on the first run of the extraction steps (E0/E1); see `dataExtraction/` for the full list (36 items marked "verify"):
- Where `bioacoustics-model-zoo` downloads Perch 2.0 weights from (possibly Kaggle Models).
- Whether Kaggle's file listing reaches all 8,444 soundscapes, and whether single-file downloads arrive zipped.
- The LILA base URL for WCS images and the size of the WCS metadata JSON.
- The iNaturalist photo URL pattern for the "large" size.
- SmartWilds file-name timestamps and which camera and recorder are co-located.
- GBIF search paging cap (≈ 100k) for the no-account fallback.
- Which MegaDetector version (MDv6 or MDv5a, MIT/Apache build); whether SINR weights are worth adding as a stretch prior (v5).
- Adaption SDK signatures, credit balance and Tamil quality.
- Whether the organisers allow pre-downloading public data.
- What exactly the organiser dataset contains (we planned for all six categories in §3 of the brief).

---

## P23. Sources

**Problem and event:** Mission 02 problem statement (`PS2_1.pdf`) · [Ooty Hacks on Unstop](https://unstop.com/hackathons/ooty-hacks-hackhere-1768100/amp)

**Datasets:**
[BirdCLEF 2024 overview (CEUR-WS Vol-3740 paper 184)](https://ceur-ws.org/Vol-3740/paper-184.pdf) ·
[BirdCLEF 2024 data counts / Lasseck 2nd place (paper 199)](https://ceur-ws.org/Vol-3740/paper-199.pdf) ·
[ESC-50](https://github.com/karolpiczak/ESC-50) ·
[GBIF API](https://api.gbif.org/v1/) ·
[LILA WCS Camera Traps](https://lila.science/datasets/wcscameratraps) ·
[LILA SWG Camera Traps](https://lila.science/datasets/swg-camera-traps) ·
[SmartWilds (arXiv 2509.18894)](https://arxiv.org/abs/2509.18894) ·
[Open-Meteo elevation API](https://open-meteo.com/en/docs/elevation-api) ·
[iNatSounds (arXiv 2506.00343)](https://arxiv.org/abs/2506.00343) ·
[BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) ·
[SSW60](https://github.com/visipedia/ssw60) ·
[Wildlife Insights downloads](https://www.wildlifeinsights.org/node/3079)

**Models:**
[Perch 2.0 (arXiv 2508.04665)](https://arxiv.org/abs/2508.04665) ·
[bioacoustics-model-zoo](https://github.com/kitzeslab/bioacoustics-model-zoo) ·
[BirdNET Geomodel](https://birdnet-team.github.io/geomodel/) ·
[BioCLIP 2 (arXiv 2505.23883)](https://arxiv.org/abs/2505.23883) ·
[Pytorch-Wildlife / MegaDetector (arXiv 2405.12930)](https://arxiv.org/abs/2405.12930) ·
[SpeciesNet](https://github.com/google/cameratrapai) ·
[AnimalCLAP (arXiv 2603.22053)](https://arxiv.org/abs/2603.22053) · [code](https://github.com/dahlian00/AnimalCLAP) · [weights](https://huggingface.co/risashinoda/animalclap) ·
[BioLingual (arXiv 2308.04978)](https://arxiv.org/abs/2308.04978) · [model](https://huggingface.co/davidrrobinson/BioLingual) ·
[NatureLM-audio (arXiv 2411.07186)](https://arxiv.org/abs/2411.07186) ·
[TaxaBind (arXiv 2411.00683)](https://arxiv.org/abs/2411.00683) ·
[SINR](https://github.com/elijahcole/sinr) · [LE-SINR](https://github.com/cvl-umass/le-sinr)

**Methods:**
[Kather et al. 2025, clustering & novel classes (arXiv 2504.06710)](https://arxiv.org/abs/2504.06710) ·
[BirdCLEF 2024 1st place write-up](https://zenn.dev/yuto_mo/articles/ad43c630729073) ·
[Open-Insect (arXiv 2503.01691)](https://arxiv.org/abs/2503.01691) ·
[NCM-Agreement (arXiv 2510.17338)](https://arxiv.org/abs/2510.17338) ·
[OpenOOD v1.5 (arXiv 2306.09301)](https://arxiv.org/abs/2306.09301) ·
[ViT OOD study (arXiv 2405.17447)](https://arxiv.org/abs/2405.17447) ·
[Generalized Category Discovery (arXiv 2201.02609)](https://arxiv.org/abs/2201.02609) ·
[Camera-trap calibration, Dussert et al. (bioRxiv)](https://www.biorxiv.org/content/10.1101/2023.11.10.566512.full) ·
[Bird-classifier calibration (arXiv 2511.08261)](https://arxiv.org/abs/2511.08261) ·
[Trusted Multi-View Classification (arXiv 2102.02051)](https://arxiv.org/abs/2102.02051) ·
[QMF (arXiv 2306.02050)](https://arxiv.org/abs/2306.02050) ·
[ARL (arXiv 2507.10203)](https://arxiv.org/abs/2507.10203) ·
[BalanceBenchmark (arXiv 2502.10816)](https://arxiv.org/abs/2502.10816) ·
[Predictive Dynamic Fusion (arXiv 2406.04802)](https://arxiv.org/abs/2406.04802) ·
[Missing-modality survey (arXiv 2409.07825)](https://arxiv.org/abs/2409.07825) ·
[Confident Learning (arXiv 1911.00068)](https://arxiv.org/abs/1911.00068) ·
[Label errors in test sets (arXiv 2103.14749)](https://arxiv.org/abs/2103.14749) ·
[cleanlab audio label errors](https://cleanlab.ai/blog/label-errors-audio-datasets) ·
[Conformal prediction across camera deployments (arXiv 2403.16336)](https://arxiv.org/abs/2403.16336) ·
[Rain detection in passive acoustics (arXiv 2309.16867)](https://arxiv.org/abs/2309.16867) ·
[Agile modeling (arXiv 2505.03071)](https://arxiv.org/abs/2505.03071) ·
[Allen-Ankins et al. 2025](https://www.frontiersin.org/journals/ecology-and-evolution/articles/10.3389/fevo.2024.1409407/full) ·
[Kalantari et al. (arXiv 2108.12857)](https://arxiv.org/abs/2108.12857)

**Similar projects:**
[Cross-Modal Corroboration (arXiv 2606.21613)](https://arxiv.org/abs/2606.21613) · [code](https://github.com/Imageomics/milu-deer-bioacoustics) ·
[Scout (arXiv 2609.22897)](https://arxiv.org/abs/2609.22897) ·
[darksound](https://github.com/ear-team/darksound) ·
[Schematic_ITS](https://github.com/AiRizzqi/Schematic_ITS) ·
[NCM-Agreement code](https://github.com/Applied-Representation-Learning-Lab/OSR) ·
[Open-Insect code](https://github.com/RolnickLab/Open-Insect) ·
[BirdCLEF 2024 (jfpuget)](https://github.com/jfpuget/birdclef-2024) ·
[BirdCLEF 2024 (arpoyda)](https://github.com/arpoyda/BirdCLEF_2024) ·
[ARL code](https://github.com/shicaiwei123/ICCV2025-ARL) ·
[QMF code](https://github.com/QingyangZhang/QMF) ·
[TMC code](https://github.com/Han-Zongbo/TMC)

**Sponsor:** [Adaption docs](https://docs.adaptionlabs.ai/)

**Other:** [Papers with Code shutdown](https://www.codesota.com/papers-with-code/shutdown) · [Xeno-canto API key note (package docs)](https://pypi.org/project/xenocanto-api/)

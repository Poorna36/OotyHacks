# Dataset Plan v5 — Camera-Visible Wildlife Focus (Mammals · Reptiles · Amphibians · Insects)

**Status:** proposal for team sign-off. **Replaces the bird-based audio data and splits** in Blueprint v4 §3 and §5. Everything else in v4 (pipeline, calibration, fusion method, evaluation protocol, licensing rules) stays.
All counts below were **queried live on 19 Dec 2026** (LILA taxonomy mapping, AnimalCLAP metadata, GBIF API).

---

## 1. The decision
| | Blueprint v4 | **v5** |
|---|---|---|
| Target taxa | Audio: birds (BirdCLEF). Images: mammals | **Mammals, reptiles, amphibians in both modalities where possible, plus insects (audio)** |
| Birds | Main audio target | **Non-target biological**: auxiliary outliers + Western Ghats soundscapes only |
| Cross-modal overlap | Almost none (birds vs mammals), so fusion couldn't be fitted on real species pairs | **Shared species in both modalities** (toad, wild boar, muntjac, sambar, palm squirrel…), so **real species-level fusion pairs** are possible. This fixes the open issue in TRAINING_STEPS T11 |

## 2. Two honest constraints (say these on the slides)
1. **Standard camera traps miss cold-blooded animals.** Their motion sensors react to body heat (PIR), so reptiles, amphibians and insects trigger them poorly. Herp camera-trap datasets (California/Ohio/Indiana "Small Animals" on LILA) used special small-animal setups. → We train herps on photos and test on real herp camera-trap frames, and report the domain gap.
2. **Reptiles are almost silent.** AnimalCLAP has only **114 reptile recordings (16 species)**, mostly geckos. → **Reptiles are image-only.** In fusion, reptile observations have no audio evidence (vacuous), which is a live example of the missing-modality requirement.

## 3. What the data actually contains (live counts)

### 3.1 Audio — AnimalCLAP dataset metadata (iNaturalist + Xeno-canto URLs)
| Class | Recordings | Species | Role in v5 |
|---|---|---|---|
| Amphibia | **42,139** | 557 | **Target** |
| Mammalia | **11,322** | 350 | **Target** (exclude bats: their echolocation is ultrasonic and Perch's 32 kHz input can't capture it) |
| Insecta | **18,970** | 298 | **Target** (Orthoptera, cicadas) + auxiliary |
| Reptilia | 114 | 16 | Too few → image-only |
| Aves | 628,468 | 6,023 | Non-target auxiliary only |

Licences are mostly CC-BY-NC(-SA/-ND): fine for research, **never re-host**. Prefer rows with `source = inat` (direct iNaturalist static URLs, no Xeno-canto key needed).

**Indian / Western Ghats species with audio** (AnimalCLAP recordings | GBIF iNat sounds from India):
Asian common toad *Duttaphrynus melanostictus* 93 | 9 · *Fejervarya* spp. 381 | — · palm squirrels *Funambulus* 104 | 39 · golden jackal *Canis aureus* 62 · muntjac *Muntiacus* 75 | 13 · wild boar *Sus scrofa* 33 · sambar *Rusa unicolor* 14 | 11 · Indian giant squirrel *Ratufa indica* 11 | 17 · Indian bullfrog *Hoplobatrachus tigerinus* 10 | 8 · bush frogs *Raorchestes* 8 | 48 · night frogs *Nyctibatrachus* 3 | 9 · *Uperodon* — | 12 · Nilgiri langur 5 | 2.
→ **Indian audio is scarce.** The audio head is trained on frogs, mammals and insects worldwide. Scarce Indian species become **test-unknowns** or **Discovery Loop few-shot** demos.

### 3.2 Insect audio — InsectSet459 (Scientific Data 2026)
26,298 files (226.6 h), **459 species: Orthoptera 310 + Cicadidae 149**, CC-BY / CC0 (no NC/ND), train/val/test CSV. Zenodo v1.1 (83.7 GB full; **pull a subset**) or the Hugging Face mirror `academic-datasets/InsectSet459`.

### 3.3 Images — camera traps (LILA taxonomy mapping, live)
| Dataset | Mammal / Reptile / Amphibian classes | Use |
|---|---|---|
| **WCS Camera Traps** | 350 / 11 / 2 (incl. *Varanus salvator*, *Rana*) | Western Ghats mammals in real trap frames: muntjac 4,895 · wild boar 1,398 · sambar 617 · leopard 470 · elephant 325 · tiger 321 · leopard cat 246 · palm civet 185 · dhole 185 · small Indian civet 88; 591,874 empty |
| **SWG Camera Traps** (Vietnam/Laos) | 60 / 4 / 0 (incl. **Bengal monitor**) | Asian-forest mammals; Bengal monitor in real trap frames |
| **California Small Animals** | 93 / 83 / 12 | Herps in real trap frames (skinks, whiptails, racers, kingsnakes, treefrogs, toads, salamanders) |
| **Ohio Small Animals** | 16 / 17 / 4 | Snakes, skinks, bullfrog, toads |
| **Indiana Small Animals** | 47 / 9 / 5 | Box turtle, racerunner, toads, salamanders |
| Island Conservation | 11 / 3 / 0 | Monitor lizards, iguanas (optional) |
| SmartWilds cameras | mammals (deer, takin, horses) | Paired audio-camera validation |

### 3.4 Images — iNaturalist research-grade photos from India (GBIF, live)
| Group | Species (photos in India) |
|---|---|
| Mammals | Nilgiri tahr 369 · Nilgiri langur 495 · Indian giant squirrel 1,692 · gaur 1,517 · lion-tailed macaque 315 · bonnet macaque 3,199 · Indian crested porcupine 454 · sloth bear 431 · sambar 2,223 · muntjac 605 · dhole 402 · palm civet 332 · three-striped palm squirrel 1,787 · Indian spotted chevrotain 34 · Nilgiri marten 16 |
| Reptiles | Bengal monitor 1,633 · oriental garden lizard 8,487 · Indian rat snake 2,059 · spectacled cobra 1,528 · Russell's viper 885 · Indian rock python 626 · keeled grass skink 1,227 · Malabar pit viper 1,130 · Western Ghats flying lizard 340 · Indian rock agama 1,112 · Horsfield's spiny lizard (Nilgiri endemic) 37 |
| Amphibians | Asian common toad 4,507 · Indian bullfrog 1,624 · skipper frog 839 · common tree frog 1,757 · Malabar gliding frog 880 · bush frogs *Raorchestes* 1,847 · dancing frogs *Micrixalus* 324 · night frogs *Nyctibatrachus* 243 · *Uperodon* 2,356 · *Minervarya* 633 |

### 3.5 Insect images (stretch)
Normal camera traps don't capture insects. Light-trap camera datasets do:
- **AMI dataset** (ECCV 2024): AMI-Traps has 2,893 expert-annotated trap images with 52,948 insects, plus AMI-GBIF with ~2.5 M reference images.
- **Open-Insect** (NeurIPS 2025): an open-set *novel-species* benchmark for moths.

Use them only if time allows, as a separate "insect light-trap" demo tab.

---

## 4. Proposed species roles (final list fixed at E1b sign-off)
**Rule:** a species has **one role across both modalities**. A known species is "known" only in the modalities where it has **≥ 25 training items**; in other modalities it has no head class, and those clips/images are excluded from the known-class test.

### 4.1 Known (target) species
| Species | Group | Image source | Audio source | Cross-modal pair? |
|---|---|---|---|---|
| Sambar | Mammal | WCS trap | AnimalCLAP + GBIF (≈ 40) | ✓ |
| Wild boar | Mammal | WCS trap | AnimalCLAP (33) | ✓ |
| Muntjac (*Muntiacus*) | Mammal | WCS trap | AnimalCLAP + GBIF (≈ 40–75) | ✓ (genus level) |
| Three-striped palm squirrel | Mammal | iNat | AnimalCLAP + GBIF (≈ 50) | ✓ |
| Asian common toad | Amphibian | iNat | AnimalCLAP + GBIF (≈ 100) | ✓ |
| Asian elephant, tiger, Asian palm civet | Mammal | WCS trap | — (image-only) | |
| Nilgiri tahr, gaur, bonnet macaque, Indian giant squirrel, Nilgiri langur | Mammal | iNat | — (image-only; too few clips) | |
| Bengal monitor, oriental garden lizard, Indian rat snake, spectacled cobra, Russell's viper, keeled grass skink | Reptile | iNat (+ SWG trap frames for monitor) | — (reptiles image-only) | |
| Indian bullfrog, common tree frog, skipper frog | Amphibian | iNat | few clips → image-only known; audio via Discovery Loop few-shot | |
| Golden jackal, *Fejervarya* frogs, ~10 global frogs/mammals with ≥ 25 iNat clips | Mixed | — | AnimalCLAP (audio-only known) | |
| ~8 Orthoptera/cicada species | Insect | — | InsectSet459 / AnimalCLAP (audio-only known) | |

### 4.2 Validation-unknown (used only to pick scores and thresholds)
Images: Malayan porcupine, mainland serow (WCS/SWG; not Western Ghats); gartersnake *Thamnophis* and a salamander *Ambystoma* (Small Animals trap frames).
Audio: 4 non-Indian frog/mammal/insect species, genus-disjoint from the test-unknowns.

### 4.3 Test-unknown (never seen while tuning; reported near vs far)
| | Near (shares genus/family with a known) | Far (family/order absent from knowns) |
|---|---|---|
| Images | Leopard (*Panthera*), leopard cat (Felidae), small Indian civet (Viverridae), **Western Ghats flying lizard** (Agamidae, endemic), **Malabar gliding frog** (Rhacophoridae, endemic) | Dhole (Canidae), Indian rock python (Pythonidae), **night frogs *Nyctibatrachus*** (Western Ghats endemic family) |
| Audio | **Bush frogs *Raorchestes*** (48 India clips), a non-target cervid | ***Nyctibatrachus*** night frogs, ***Uperodon***, gecko calls (reptile, taxon absent) |

**Discovery Loop demo species** (few-shot, not in metrics): Horsfield's spiny lizard (37 photos, Nilgiri endemic), Nilgiri marten (16 photos).

### 4.4 Auxiliary outliers and noise
- **Birds** (BirdCLEF 2024 Western Ghats, ≤ 60 species × 10 clips) → "non-target biological" outlier exposure. They dominate real forest soundscapes, so the system must not call them noise or a known frog.
- **Herps from Small Animals** (US species, genus-disjoint) → image outlier exposure in the trap domain.
- **Noise:** ESC-50 abiotic/human + WCS empty and night frames (unchanged).
- **Soundscapes:** 150 BirdCLEF 2024 Western Ghats soundscapes, kept. They are real Western Ghats forest audio, with frogs, insects and mammals at dusk and night. Used for self-training, clustering and the demo.

---

## 5. What changes in the models and pipeline
| Item | Change | Why |
|---|---|---|
| Audio encoder | Perch 2.0 stays (covers amphibians, mammals, insects). **Run an A/B against AnimalCLAP/BioLingual embeddings on the val split** | The Kather et al. clustering evidence was bird-only and must be re-checked for frogs/mammals |
| Weak-label chunk filter (T3) | Perch top-k filter only for species Perch has a class for; otherwise an **energy/activity detector** (frames above the noise floor) | Perch's output classes don't cover every frog/mammal |
| Insect-aware noise gate (T6) | Insect choruses (cicadas, crickets) are **broadband and have high spectral flatness, which looks like rain**. Train the gate with insects as *biological* positives; artefact rules use periodicity/pulse rate, not flatness alone | Otherwise the gate throws away a whole target taxon |
| Bats | Excluded from audio targets | Ultrasonic; heterodyne/time-expanded recordings are inconsistent |
| Location prior | **Replace BirdNET Geomodel** (birds only) with **GBIF Nilgiris density by class** (Mammalia/Reptilia/Amphibia/Insecta) + DEM elevation; **SINR** (trained on all iNaturalist taxa) as stretch | Covers all target taxa |
| Image domain gap | Herp/endemic known classes come from **photos**; test also on **real trap frames** (Small Animals, SWG monitor); add IR-greyscale / blur / low-resolution copies at train time | Avoid "photo style = species" shortcut |
| Fusion λ fitting (T11) | Now uses **real species-level pairs** from shared species (toad, boar, muntjac, sambar, palm squirrel) + SmartWilds | The bird/mammal mismatch is gone |
| Taxonomy head (T12) | AnimalCLAP/BioLingual family prompts for **Western Ghats frog, mammal and insect families** (Rhacophoridae, Nyctibatrachidae, Micrixalidae, Dicroglossidae, Bufonidae, Sciuridae, Cervidae, Gryllidae, Tettigoniidae, Cicadidae…) | Unknown frogs placed at family level is a strong discovery story (Western Ghats amphibians are highly endemic) |

## 6. Download plan changes (Extraction Plan)
| Step | v4 | v5 |
|---|---|---|
| E1 | BirdCLEF metadata | **AnimalCLAP `all_metadata.csv` (≈ 300 MB)** → filter class ∈ {Amphibia, Mammalia, Insecta} (no bats; plus reserved gecko calls), `source = inat` preferred; + InsectSet459 annotation CSV; + LILA taxonomy mapping; BirdCLEF metadata only for the auxiliary birds |
| E2 | ≈ 2–3.7k BirdCLEF clips | **≈ 2.5–3k frog/mammal/insect clips** from iNat static URLs (4 workers, polite) + InsectSet459 subset; ≤ 600 BirdCLEF bird clips (auxiliary) + 150 soundscapes |
| E2b | — | **GBIF India sound occurrences** (iNat datasetKey, `mediaType=Sound`) for the Indian test-unknowns |
| E4 | WCS frames | WCS + **SWG** (Bengal monitor, Asian mammals) + **Small Animals** subsets (herps in traps) |
| E5 | 4 endemics × 100 | **~25 Indian mammal/reptile/amphibian species × 100–150 photos** (§3.4) |
| E6–E9 | unchanged | unchanged |

**Size estimate:** audio ≈ 2.5–3.5 GB (iNat WAVs can be large; trim to ≤ 60 s and store as FLAC); images ≈ 2–2.5 GB. Total data ≈ 6 GB + weights ≈ 4 GB. Still fits the ≥ 20 GB disk rule.

## 7. Updates needed in the team PDFs (they can't be edited from here)
- Blueprint v4 §0, §1 (Perch/Kather rows: note they are bird-centred), §3 D1, §5 audio table, §6 step 1/3/7/9, §8 intake: replace with this plan.
- Extraction Plan §0 checklist: BirdCLEF rules are still needed (auxiliary birds + soundscapes); add AnimalCLAP and InsectSet459 to §1 and §3; E2/E4/E5 as in §6 above.

# 07 — Risks and fallbacks

| Risk | Sign | What we do |
|---|---|---|
| Kaggle returns 403 | E0 or E1 fails on BirdCLEF | That account hasn't accepted the BirdCLEF 2024 rules: accept on the website, retry. Only auxiliary birds and soundscapes depend on Kaggle now. Last resort: BirdSet (Hugging Face) for auxiliary birds; SmartWilds audio for the soundscape demo |
| Kaggle per-file downloads slow or throttled | E2 rate < 1 file/s | Drop to 3 workers; or run the embedding step in a Kaggle notebook where the data is already mounted (`/kaggle/input/birdclef-2024`) and download only embeddings + demo clips; or pull the full zip (≈ 23 GB, reported) overnight |
| GBIF download job slow | `gbif status` still `RUNNING` after 1 h | Keep waiting (it's async); meanwhile `gbif fallback`: paged `occurrence/search` for Mammalia, Amphibia and Reptilia in the box (small), Insecta via species facets (paging cap ≈ 100k, verify); birds aren't needed for the prior (non-target) |
| No GBIF account | E0 ✗ GBIF | Same fallback; the DOI citation is then replaced by the search-API query URLs |
| LILA URL changes | E4 404s | Switch the base URL to the AWS or Azure mirror listed in LILA's dataset index |
| WCS species counts lower than planned | E1b shows < cap | Take all available; record the shortfall in `splits.md` |
| iNat photos fewer than the cap in India | E5 count low | Widen to all countries (never for endemics) |
| iNaturalist audio URLs throttled or moved | E2 rate < 0.5 file/s or 403/429 | Drop to 2 workers with backoff; use Xeno-canto rows (key needed) or InsectSet459/GBIF sound URLs for missing species |
| Too few frog/mammal clips for a planned known species | E1b eligibility | Make it image-only known, or an audio few-shot (Discovery Loop) species; never lower the 25-clip rule silently |
| Open-Meteo rate limit | 429s | 100 coordinates per call, 1 call/s, cache; coordinates rounded to 0.001° |
| SmartWilds file names carry no timestamps | E9 can't choose a window | Read EXIF from ~50 camera files and file metadata for audio, then choose |
| SmartWilds has no species labels | λ can't be fitted on it | Label ≈ 100 paired events with BioCLIP 2 + a person checking; otherwise fit λ on simulated pairs only and say so |
| Adaption credits low | `estimate` cost too high | Smaller batches; cache every output; template text as fallback |
| Model download fails at the venue | E10 errors | Run E10 before the event; caches live in `models/` |
| Venue Wi-Fi slow or down | Everything slow | Pre-download at home; bring `data/` and `models/` on an SSD; every step resumes |
| Disk full | Write errors | E0 checks ≥ 20 GB; `--dry-run` prints planned bytes per step |
| Organiser data in an unexpected format | E12 adapter missing | Profile first (inventory + columns), write the smallest adapter that fills the manifest, time box 2 h |

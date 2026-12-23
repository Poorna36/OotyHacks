# 08 — Extractor code spec (`ooty_data` package)

Written so AI agents can build it module by module. Python 3.12, type hints everywhere, `ruff` + `pytest`. One module per source; shared behaviour (HTTP, manifests, logs, config) lives in `core/` and is never re-implemented in a source module.

## 1. Package layout
```
ooty_data/
  __main__.py          → cli.main()
  cli.py               argparse subcommands (below); common flags
  core/config.py       loads .env (python-dotenv) + config/sources.yaml + config/splits.yaml; validates required keys per step
  core/http.py         requests Session: User-Agent, per-host semaphores + rate limits, retries/backoff, download_file() with .part + Range resume + verify
  core/manifest.py     Manifest (pyarrow): upsert by (source, item_id), read plan_*.parquet, schema from 05
  core/log.py          JSONL logger with secret redaction
  core/runrecord.py    run records (git commit, config hash, split hash, counts)
  core/verify.py       audio decode (soundfile), image decode (Pillow), sha256
  sources/animalclap.py  insectset.py  birdclef.py  lila.py  esc50.py  gbif.py  wcs.py  inat.py  iucn.py  dem.py  smartwilds.py  weights.py  adaption.py  organiser.py
  build/names.py       GBIF match + flags + review sheet
  build/splits.py      the algorithm in 04 (pure functions + a thin I/O wrapper)
  build/checks.py      the checks in 06
  build/health.py      data_health.json for the dashboard
  doctor.py            E0
tests/
  test_splits.py  test_names.py  test_manifest.py  test_http.py  test_esc50.py  test_checks.py  test_gbif_predicate.py
  fixtures/        synthetic AnimalCLAP all_metadata.csv rows (frogs, mammals, insects, one bat, one bird), synthetic train_metadata.csv, tiny COCO-CT JSON, GBIF match responses
Makefile           doctor metadata splits audio noise images registry priors smartwilds weights adaption checks health
config/sources.yaml   config/splits.yaml   (copied from dataExtraction/config-examples)
```

## 2. CLI
`python -m ooty_data <command> [options]`

| Command | Sub-commands / notable options |
|---|---|
| `doctor` | `--skip-network` |
| `metadata` | `--only animalclap,insectset,birdclef,wcs,swg,small_animals,esc50,smartwilds,lila` |
| `names` | `--source animalclap,insectset,birdclef,wcs,swg,small_animals,inat,gbif` |
| `splits` | `--freeze`, `--accept-all-flags` (smoke tests only), `--seed` |
| `animalclap` | `--workers 4`, `--max-seconds 60` |
| `insectset` | `--workers 4` |
| `birdclef` | `--what aux,soundscapes` |
| `lila` | `--datasets swg,small_animals` |
| `esc50` | — |
| `gbif` | `submit`, `status`, `fetch`, `fallback` |
| `wcs` · `inat` · `iucn` · `dem` · `smartwilds` · `weights` | — |
| `adaption` | `estimate`, `invent`, `adaptive`, `translate` |
| `organiser` | `--path <dir>` |
| `checks` · `health` | — |

Common options on every download command: `--limit N`, `--dry-run` (prints planned files and bytes), `--workers N`, `--retry-failed`, `--force` (re-download even if present).

Exit codes: 0 success · 1 a check or step FAILED · 2 configuration/credential error · 3 partial (some items failed; see the retry list).

## 3. Module contract
Every source module exposes:
```python
def plan(cfg: Config, manifest: Manifest) -> list[Item]: ...         # what should exist (from plan_*.parquet or source listing)
def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult: ...  # downloads; upserts manifest rows; never raises on one bad item
```
`Item` = `item_id, url, local_path, role, split, species_*, licence, attribution, extra: dict`. `RunResult` = counts + failures. The CLI wraps `plan` → `fetch` → run record.

## 4. Tests (no network in tests; responses come from `tests/fixtures`)
| Test | Proves |
|---|---|
| `test_splits.py` | Same seed → identical output; known/unknown/aux disjoint; aux genus-disjoint from unknowns; near/far rule; recordist grouping; caps respected; reserved Indian unknowns kept; one role per species across modalities; no Chiroptera in audio; reserved gecko calls survive the class filter and no other reptile audio does; image roles are never overridden in audio; birds only as auxiliary |
| `test_names.py` | Every flag rule in `04` § 1 fires on fixture responses; the trap list is applied |
| `test_manifest.py` | Upsert never duplicates; schema enforced; required columns non-null |
| `test_http.py` | Resume from `.part`; retry on 429 with `Retry-After`; per-host concurrency cap (local test server) |
| `test_esc50.py` | Classes 0–9, 13, 14 → `probe`; all others → `noise` with the right sub-group |
| `test_gbif_predicate.py` | Predicate JSON equals the one in `sources/D3` |
| `test_checks.py` | Each check passes on good fixtures and fails on a crafted bad one |

## 5. Rules for AI agents building this package
- Read `05-layout-and-manifests.md` and the relevant `sources/*.md` before writing a module.
- Never hard-code secrets, URLs or counts: URLs and caps come from `config/*.yaml`, secrets from `.env`.
- Use `core/http.download_file` for every download and `core/manifest` for every record.
- A module is done when: its tests pass, `--limit 2` works against the real source, `--dry-run` prints sizes, and a rerun skips everything.
- Commits: conventional style (`feat(wcs): frame sampler`), no AI attribution trailers.

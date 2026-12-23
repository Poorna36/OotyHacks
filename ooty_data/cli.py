"""CLI entrypoint for `python -m ooty_data`."""

from __future__ import annotations

import argparse
from pathlib import Path

from ooty_data.build.checks import run_checks
from ooty_data.build.health import build_health
from ooty_data.build.names import run_names
from ooty_data.build.silver import build_silver
from ooty_data.build.splits import run_splits
from ooty_data.core.config import load_config
from ooty_data.core.log import utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.core.runrecord import write_run_record
from ooty_data.doctor import run_doctor
from ooty_data.sources import (
    adaption,
    animalclap,
    birdclef,
    dem,
    esc50,
    gbif,
    inat,
    insectset,
    iucn,
    lila,
    organiser,
    smartwilds,
    wcs,
    weights,
)
from ooty_data.sources.base import RunOptions


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--limit", type=int, default=None, help="Limit number of items (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="Print plan without downloading")
    p.add_argument("--workers", type=int, default=None, help="Override worker count")
    p.add_argument("--retry-failed", action="store_true", help="Retry only failed items")
    p.add_argument("--force", action="store_true", help="Re-download existing files")


def _opts(args: argparse.Namespace) -> RunOptions:
    return RunOptions(
        limit=getattr(args, "limit", None),
        dry_run=bool(getattr(args, "dry_run", False)),
        workers=getattr(args, "workers", None),
        retry_failed=bool(getattr(args, "retry_failed", False)),
        force=bool(getattr(args, "force", False)),
        max_seconds=int(getattr(args, "max_seconds", 60) or 60),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ooty_data", description="Beyond the Canopy data extraction CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor")
    p_doc.add_argument("--skip-network", action="store_true")

    p_meta = sub.add_parser("metadata")
    p_meta.add_argument("--only", default="animalclap,insectset,birdclef,wcs,lila,esc50,smartwilds,gbif_sound")

    p_names = sub.add_parser("names")
    p_names.add_argument("--source", default=None)
    p_names.add_argument("--limit", type=int, default=None)

    p_splits = sub.add_parser("splits")
    p_splits.add_argument("--freeze", action="store_true")
    p_splits.add_argument("--accept-all-flags", action="store_true")
    p_splits.add_argument("--seed", type=int, default=None)

    for nm in ("animalclap", "insectset", "esc50", "wcs", "inat", "iucn", "dem", "smartwilds", "weights"):
        sp = sub.add_parser(nm)
        _add_common_flags(sp)
        if nm == "animalclap":
            sp.add_argument("--max-seconds", type=int, default=60)
        if nm == "insectset":
            sp.add_argument("--from-shard-plan", action="store_true")
            sp.add_argument("--max-seconds", type=int, default=60)

    p_bc = sub.add_parser("birdclef")
    _add_common_flags(p_bc)
    p_bc.add_argument("--what", default="aux,soundscapes")

    p_lila = sub.add_parser("lila")
    _add_common_flags(p_lila)
    p_lila.add_argument("--datasets", default="swg,small_animals")

    p_gbif = sub.add_parser("gbif")
    p_gbif.add_argument("action", choices=["submit", "status", "fetch", "fallback", "sounds", "sounds_meta"])
    _add_common_flags(p_gbif)
    p_gbif.add_argument("--max-seconds", type=int, default=60)

    p_ad = sub.add_parser("adaption")
    p_ad.add_argument("stage", choices=["estimate", "invent", "adaptive", "translate"])
    _add_common_flags(p_ad)

    p_org = sub.add_parser("organiser")
    p_org.add_argument("--path", required=True)
    p_org.add_argument("--no-copy", action="store_true")

    sub.add_parser("checks")
    sub.add_parser("health")
    p_silver = sub.add_parser("silver")
    p_silver.add_argument("--workers", type=int, default=8)

    args = parser.parse_args(argv)
    cfg = load_config()
    cfg.ensure_dirs()
    started = utc_now_iso()

    if args.cmd == "doctor":
        ok, out_path, checks = run_doctor(cfg, skip_network=args.skip_network)
        for c in checks:
            mark = "OK" if c["ok"] else ("FAIL" if c["required"] else "WARN")
            print(f"[{mark}] {c['name']}: {c['detail']}")
        print(f"Wrote {out_path}")
        return 0 if ok else 1

    if args.cmd == "metadata":
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        errors: list[str] = []
        for name, fn in (
            ("animalclap", lambda: animalclap.fetch_metadata(cfg)),
            ("insectset", lambda: insectset.fetch_metadata(cfg)),
            ("birdclef", lambda: birdclef.fetch_metadata(cfg)),
            ("wcs", lambda: wcs.fetch_metadata(cfg)),
            ("lila", lambda: lila.fetch_metadata(cfg)),
            ("esc50", lambda: esc50.fetch_metadata(cfg)),
            ("smartwilds", lambda: smartwilds.fetch_metadata(cfg)),
            ("gbif_sound", lambda: gbif.fetch_india_sound_metadata(cfg)),
        ):
            if name not in only:
                continue
            print(f"==> metadata: {name}")
            try:
                res = fn()
                print(f"    done: {res}")
            except Exception as e:
                print(f"    ERROR: {type(e).__name__}: {e}")
                errors.append(f"{name}: {e}")
        write_run_record(cfg, "metadata", started_at=started, args={"only": sorted(only)}, counts={"errors": len(errors)}, notes="; ".join(errors))
        return 3 if errors else 0

    if args.cmd == "names":
        srcs = [x.strip() for x in args.source.split(",")] if args.source else None
        df, fdf = run_names(cfg, sources=srcs, limit=args.limit)
        print(f"Matched {len(df)} names ({len(fdf)} flagged -> {cfg.review_dir / 'name_flags.csv'})")
        return 0

    if args.cmd == "splits":
        ok, msg, sh = run_splits(cfg, freeze=args.freeze, accept_all_flags=args.accept_all_flags, seed=args.seed)
        print(msg)
        if ok:
            write_run_record(cfg, "splits", started_at=started, args=vars(args), counts={}, split_hash=sh)
        return 0 if ok else 1

    if args.cmd == "gbif":
        if args.action == "submit":
            st = gbif.submit(cfg)
            print(st)
            return 0
        if args.action == "status":
            print(gbif.status(cfg))
            return 0
        if args.action == "fetch":
            print(gbif.fetch_download(cfg))
            return 0
        if args.action == "fallback":
            print(gbif.fallback(cfg, limit=args.limit))
            return 0
        if args.action == "sounds_meta":
            print(gbif.fetch_india_sound_metadata(cfg))
            return 0
        if args.action == "sounds":
            m = Manifest(cfg.manifests_dir / "gbif_sound.parquet")
            items = gbif.plan_sounds(cfg, m)
            r = gbif.fetch_sounds(cfg, items, _opts(args))
            print(r.to_counts())
            return r.exit_code()

    if args.cmd == "adaption":
        r = adaption.run_stage(cfg, args.stage, _opts(args))
        return r.exit_code()

    if args.cmd == "organiser":
        out = organiser.ingest_organiser_folder(cfg, Path(args.path), copy=not args.no_copy)
        print(f"Ingested {out['counts']} -> {out['dest']} (profile: {out['review']})")
        return 0

    if args.cmd == "checks":
        results, out_path = run_checks(cfg)
        for c in results:
            print(f"[{c.status}] #{c.num} {c.name}: {c.detail}")
        print(f"Wrote {out_path}")
        return 1 if any(c.status == "FAIL" for c in results) else 0

    if args.cmd == "health":
        out = build_health(cfg)
        print(f"Wrote {out}")
        return 0

    if args.cmd == "silver":
        summary = build_silver(cfg, workers=int(args.workers))
        print(summary)
        return 0

    if args.cmd == "insectset" and getattr(args, "from_shard_plan", False):
        r = insectset.extract_from_shard_plan(
            cfg,
            max_seconds=int(getattr(args, "max_seconds", 60) or 60),
            dry_run=bool(args.dry_run),
            limit_shards=args.limit,
        )
        write_run_record(cfg, "insectset_shards", started_at=started, args=vars(args), counts=r.to_counts(), bytes_downloaded=r.bytes_downloaded)
        print(f"insectset_shards: ok={r.ok} skipped={r.skipped} failed={r.failed} bytes={r.bytes_downloaded}")
        return r.exit_code()

    # Source fetch dispatch
    dispatch = {
        "animalclap": (animalclap.plan, animalclap.fetch, "animalclap.parquet"),
        "insectset": (insectset.plan, insectset.fetch, "insectset.parquet"),
        "birdclef": (lambda c, m: birdclef.plan(c, m, what=args.what), birdclef.fetch, "birdclef.parquet"),
        "lila": (lambda c, m: lila.plan(c, m, datasets=args.datasets), lila.fetch, "lila_extra.parquet"),
        "esc50": (esc50.plan, esc50.fetch, "esc50.parquet"),
        "wcs": (wcs.plan, wcs.fetch, "wcs.parquet"),
        "inat": (inat.plan, inat.fetch, "inat.parquet"),
        "iucn": (iucn.plan, iucn.fetch, "iucn.parquet"),
        "dem": (dem.plan, dem.fetch, "dem.parquet"),
        "smartwilds": (smartwilds.plan, smartwilds.fetch, "smartwilds.parquet"),
        "weights": (weights.plan, weights.fetch, "models.parquet"),
    }
    plan_fn, fetch_fn, mfile = dispatch[args.cmd]
    manifest = Manifest(cfg.manifests_dir / mfile)
    items = plan_fn(cfg, manifest)
    opts = _opts(args)
    result = fetch_fn(cfg, items, opts)
    if not opts.dry_run:
        write_run_record(cfg, args.cmd, started_at=started, args=vars(args), counts=result.to_counts(), bytes_downloaded=result.bytes_downloaded)
    print(f"{args.cmd}: ok={result.ok} skipped={result.skipped} failed={result.failed} bytes={result.bytes_downloaded}")
    return result.exit_code()

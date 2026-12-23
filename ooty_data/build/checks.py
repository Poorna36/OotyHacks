"""Acceptance checks (dataExtraction/06-acceptance-checks.md)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.manifest import read_all_manifests, read_plan
from ooty_data.core.runrecord import read_frozen_split_hash
from ooty_data.core.verify import verify_audio, verify_image


@dataclass
class CheckResult:
    num: int
    name: str
    status: str  # PASS, WARN, FAIL
    detail: str


def check_species_roles(df: pd.DataFrame) -> CheckResult:
    if df.empty or "species_key" not in df.columns:
        return CheckResult(5, "Species roles", "WARN", "No manifest rows")
    sub = df[df["species_key"].notna() & (df["species_key"] != "") & (~df["role"].isin(["none", "noise", "soundscape_train", "soundscape_demo", "registry", "model"]))]
    if sub.empty:
        return CheckResult(5, "Species roles", "PASS", "0 violations")
    role_counts = sub.groupby("species_key")["role"].nunique()
    bad = role_counts[role_counts > 1]
    if len(bad) > 0:
        return CheckResult(5, "Species roles", "FAIL", f"{len(bad)} species in multiple roles: {list(bad.index[:5])}")
    return CheckResult(5, "Species roles", "PASS", f"{sub['species_key'].nunique()} species, 0 violations")


def check_genus_disjoint_aux(df: pd.DataFrame, genus_lookup: dict[str, str] | None = None) -> CheckResult:
    if df.empty:
        return CheckResult(6, "Genus-disjoint auxiliaries", "WARN", "No manifest rows")

    def _genus(row: pd.Series) -> str:
        sk = str(row.get("species_key") or "")
        if genus_lookup and sk in genus_lookup:
            return genus_lookup[sk].lower()
        sci = str(row.get("scientific_name") or "").strip()
        return sci.split()[0].lower() if sci else ""

    aux = df[df["role"] == "aux"]
    unk = df[df["role"].isin(["val_unknown", "test_unknown"])]
    aux_g = {g for g in aux.apply(_genus, axis=1) if g}
    unk_g = {g for g in unk.apply(_genus, axis=1) if g}
    overlap = sorted(aux_g & unk_g)
    if overlap:
        return CheckResult(6, "Genus-disjoint auxiliaries", "FAIL", f"Overlap genera: {overlap[:10]}")
    return CheckResult(6, "Genus-disjoint auxiliaries", "PASS", f"aux={len(aux_g)} genera, unk={len(unk_g)} genera, overlap=0")


def check_grouped_splits(df: pd.DataFrame) -> CheckResult:
    if df.empty:
        return CheckResult(7, "Grouped splits", "WARN", "No manifest rows")
    known = df[(df["role"] == "known") & (df["split"].isin(["train", "val", "test"])) & (df["group_id"].notna()) & (df["group_id"] != "")]
    if known.empty:
        return CheckResult(7, "Grouped splits", "WARN", "No grouped known rows")
    violations = 0
    # Audio: author never in two splits of same species
    audio_srcs = {"animalclap", "insectset", "birdclef", "gbif_sound"}
    aud = known[known["source"].isin(audio_srcs)]
    if not aud.empty:
        gc = aud.groupby(["species_key", "group_id"])["split"].nunique()
        violations += int((gc > 1).sum())
    # Images: location/photographer never in two splits of same species
    img = known[~known["source"].isin(audio_srcs)]
    if not img.empty:
        gc_img = img.groupby(["species_key", "group_id"])["split"].nunique()
        violations += int((gc_img > 1).sum())
    if violations > 0:
        return CheckResult(7, "Grouped splits", "FAIL", f"{violations} group leakage violations")
    return CheckResult(7, "Grouped splits", "PASS", "0 group leakage violations")


def check_exact_duplicates(df: pd.DataFrame) -> CheckResult:
    if df.empty:
        return CheckResult(8, "Exact duplicates", "WARN", "No manifest rows")
    sub = df[(df["split"].isin(["train", "val", "test"])) & (df["sha256"].notna()) & (df["sha256"] != "")]
    if sub.empty:
        return CheckResult(8, "Exact duplicates", "WARN", "No hashed split rows")
    sc = sub.groupby("sha256")["split"].nunique()
    bad = int((sc > 1).sum())
    if bad > 0:
        return CheckResult(8, "Exact duplicates", "FAIL", f"{bad} sha256 hashes appear in multiple splits")
    return CheckResult(8, "Exact duplicates", "PASS", "0 cross-split exact duplicates")


def check_licences(df: pd.DataFrame) -> CheckResult:
    if df.empty:
        return CheckResult(4, "Licences", "WARN", "No manifest rows")
    ok_rows = df[df["status"].isin(["ok", "skipped"])]
    if ok_rows.empty:
        return CheckResult(4, "Licences", "WARN", "No ok rows")
    missing_lic = int((ok_rows["licence"].isna() | (ok_rows["licence"].astype(str).str.strip() == "") | (ok_rows["licence"].astype(str) == "unknown")).sum())
    missing_att = int((ok_rows["attribution"].isna() | (ok_rows["attribution"].astype(str).str.strip() == "")).sum())
    if missing_lic > 0 or missing_att > 0:
        return CheckResult(4, "Licences", "FAIL", f"missing_licence={missing_lic}, missing_attribution={missing_att}")
    return CheckResult(4, "Licences", "PASS", f"{len(ok_rows)} rows have licence and attribution")


def check_name_flags(flags_path: Path) -> CheckResult:
    if not flags_path.exists():
        return CheckResult(13, "Names", "WARN", "name_flags.csv not yet generated")
    fdf = pd.read_csv(flags_path, dtype=str).fillna("")
    if fdf.empty:
        return CheckResult(13, "Names", "PASS", "0 flagged names")
    pending = int((fdf["decision"].str.strip() == "").sum()) if "decision" in fdf.columns else len(fdf)
    if pending > 0:
        return CheckResult(13, "Names", "FAIL", f"{pending} flagged names missing decision")
    return CheckResult(13, "Names", "PASS", f"All {len(fdf)} flagged names decided")


def run_checks(cfg: Config) -> tuple[list[CheckResult], Path]:
    df = read_all_manifests(cfg.manifests_dir)
    results: list[CheckResult] = []

    # 1. Counts vs plan
    plan_audio = read_plan(cfg.manifests_dir / "plan_audio.parquet")
    if plan_audio.empty:
        results.append(CheckResult(1, "Counts", "WARN", "No plan_audio.parquet"))
    else:
        ok_aud = df[df["source"].isin(["animalclap", "insectset", "birdclef", "gbif_sound"]) & df["status"].isin(["ok", "skipped"])]
        pcts = []
        failed_roles = []
        for role, grp in plan_audio.groupby("role"):
            planned = len(grp)
            got = int((ok_aud["role"] == role).sum())
            pct = (got / planned * 100.0) if planned else 100.0
            pcts.append(f"{role}={got}/{planned} ({pct:.1f}%)")
            if pct < 95.0:
                failed_roles.append(role)
        status = "PASS" if not failed_roles else "FAIL"
        results.append(CheckResult(1, "Counts", status, "; ".join(pcts)))

    # 2. Audio decodes (check sample or all ok audio)
    aud_rows = df[df["source"].isin(["animalclap", "insectset", "birdclef", "gbif_sound", "esc50"]) & df["status"].isin(["ok", "skipped"])]
    if aud_rows.empty:
        results.append(CheckResult(2, "Audio decodes", "WARN", "No audio rows"))
    else:
        bad_aud = 0
        bad_sr = 0
        bad_dur = 0
        for _, r in aud_rows.iterrows():
            p = cfg.resolve_path(str(r["local_path"]))
            info = verify_audio(p)
            if not info.ok:
                bad_aud += 1
            else:
                if r["source"] == "birdclef" and info.sample_rate != 32000:
                    bad_sr += 1
                if r["source"] in ("animalclap", "insectset", "gbif_sound") and info.duration_s > 60.5:
                    bad_dur += 1
        if bad_aud or bad_sr or bad_dur:
            results.append(CheckResult(2, "Audio decodes", "FAIL", f"bad={bad_aud}, bad_birdclef_sr={bad_sr}, over_60s={bad_dur}"))
        else:
            results.append(CheckResult(2, "Audio decodes", "PASS", f"{len(aud_rows)} files decoded OK"))

    # 3. Images decode
    img_rows = df[df["source"].isin(["wcs", "swg", "small_animals", "inat"]) & df["status"].isin(["ok", "skipped"])]
    if img_rows.empty:
        results.append(CheckResult(3, "Images decode", "WARN", "No image rows"))
    else:
        bad_img = 0
        for _, r in img_rows.iterrows():
            p = cfg.resolve_path(str(r["local_path"]))
            if not verify_image(p).ok:
                bad_img += 1
        results.append(CheckResult(3, "Images decode", "PASS" if bad_img == 0 else "FAIL", f"{len(img_rows) - bad_img}/{len(img_rows)} OK"))

    # 4-8
    results.append(check_licences(df))
    results.append(check_species_roles(df))
    genus_lookup: dict[str, str] = {}
    nm_path = cfg.bronze_dir / "names" / "matched_names.parquet"
    if nm_path.exists():
        ndf = pd.read_parquet(nm_path)
        for _, r in ndf.iterrows():
            if r.get("species_key") and r.get("genus"):
                genus_lookup[str(r["species_key"])] = str(r["genus"])
    results.append(check_genus_disjoint_aux(df, genus_lookup))
    results.append(check_grouped_splits(df))
    results.append(check_exact_duplicates(df))

    # 9. GBIF
    gbif_rows = df[(df["source"] == "gbif") & df["status"].isin(["ok", "skipped"])]
    if gbif_rows.empty:
        results.append(CheckResult(9, "GBIF", "WARN", "No GBIF download/fallback recorded yet"))
    else:
        extra_str = str(gbif_rows.iloc[0].get("extra_json") or "{}")
        extra = json.loads(extra_str) if extra_str else {}
        results.append(CheckResult(9, "GBIF", "PASS" if extra.get("doi") else "WARN", f"rows={extra.get('total_records', 'fallback')} doi={extra.get('doi', 'none (fallback)')}"))

    # 10. IUCN
    iucn_pq = cfg.bronze_dir / "iucn" / "categories.parquet"
    if not iucn_pq.exists():
        results.append(CheckResult(10, "IUCN", "WARN", "categories.parquet missing"))
    else:
        idf = pd.read_parquet(iucn_pq)
        pct = float(idf["code"].notna().mean() * 100.0) if not idf.empty else 0.0
        results.append(CheckResult(10, "IUCN", "PASS" if pct >= 90.0 else "FAIL", f"{len(idf)} species, {pct:.1f}% answered"))

    # 11. DEM
    dem_pq = cfg.bronze_dir / "dem" / "elevation.parquet"
    if not dem_pq.exists():
        results.append(CheckResult(11, "DEM", "WARN", "elevation.parquet missing"))
    else:
        ddf = pd.read_parquet(dem_pq)
        ooty = ddf[(ddf["lat_r"].sub(11.41).abs() < 0.01) & (ddf["lon_r"].sub(76.70).abs() < 0.01)]
        if not ooty.empty:
            elev = float(ooty["elevation_m"].iloc[0])
            ok = abs(elev - 2236.0) <= 100.0
            results.append(CheckResult(11, "DEM", "PASS" if ok else "FAIL", f"{len(ddf)} pts; Ooty={elev:.1f} m"))
        else:
            results.append(CheckResult(11, "DEM", "PASS", f"{len(ddf)} pts (Ooty point not queried)"))

    # 12. SmartWilds
    sw_rows = df[(df["source"] == "smartwilds") & df["status"].isin(["ok", "skipped"])]
    results.append(CheckResult(12, "SmartWilds", "PASS" if not sw_rows.empty else "WARN", f"{len(sw_rows)} files"))

    # 13. Names
    results.append(check_name_flags(cfg.review_dir / "name_flags.csv"))

    # 14. Split hash
    sh = read_frozen_split_hash(cfg)
    results.append(CheckResult(14, "Split hash", "PASS" if sh else "WARN", sh or "Not frozen"))

    # 15. Models
    m_pq = cfg.manifests_dir / "models.parquet"
    if not m_pq.exists():
        results.append(CheckResult(15, "Models", "WARN", "models.parquet missing"))
    else:
        mdf = pd.read_parquet(m_pq)
        bad_m = int((mdf["status"] != "ok").sum()) if "status" in mdf.columns else 0
        results.append(CheckResult(15, "Models", "PASS" if bad_m == 0 and not mdf.empty else "FAIL", f"{len(mdf)} models, bad={bad_m}"))

    # Write report
    out = cfg.review_dir / "checks.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Acceptance Checks (`data/review/checks.md`)",
        "",
        "| # | Check | Status | Detail |",
        "|---:|---|---|---|",
    ]
    for c in results:
        lines.append(f"| {c.num} | {c.name} | **{c.status}** | {c.detail} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results, out

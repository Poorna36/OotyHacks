"""Build data_health.json for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ooty_data.build.checks import run_checks
from ooty_data.core.config import Config
from ooty_data.core.log import utc_now_iso
from ooty_data.core.manifest import read_all_manifests


def build_health(cfg: Config) -> Path:
    df = read_all_manifests(cfg.manifests_dir)
    checks, _ = run_checks(cfg)

    sources_out: list[dict[str, Any]] = []
    if not df.empty:
        for src, grp in df.groupby("source"):
            total = len(grp)
            ok = int(grp["status"].isin(["ok", "skipped"]).sum())
            failed = int((grp["status"] == "failed").sum())
            quarantined = int((grp["status"] == "quarantined").sum())
            missing_pct = round(failed / total * 100.0, 2) if total else 0.0
            lics = sorted({str(x) for x in grp["licence"].dropna().unique() if str(x).strip()})
            status = "good" if failed == 0 and quarantined == 0 else ("warning" if missing_pct < 5.0 else "serious")
            sources_out.append(
                {
                    "source": str(src),
                    "files": total,
                    "ok": ok,
                    "failed": failed,
                    "quarantined": quarantined,
                    "missing_pct": missing_pct,
                    "licences": lics,
                    "status": status,
                }
            )

    payload = {
        "generated_at": utc_now_iso(),
        "sources": sources_out,
        "checks": [{"num": c.num, "name": c.name, "status": c.status, "detail": c.detail} for c in checks],
        "overall": "fail" if any(c.status == "FAIL" for c in checks) else ("warn" if any(c.status == "WARN" for c in checks) else "pass"),
    }
    out = cfg.gold_dir / "app" / "data_health.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out

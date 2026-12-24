"""`python -m ooty_audio plan|download|field|embed|fit|fit-noise|ablate|evaluate` (from the repo root).

`plan` measures sizes and downloads no sound. `field` downloads raw forest recordings with notes on what was heard.
`embed noise|field|clean|mixed|stress10|stress5|stress0` makes the features.
`fit-noise` fits what kind of noise a recording is (after `embed noise`); it leaves the sound model as it is.
`evaluate` scores the held-out test recordings: run it after every choice is final.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ooty_audio", description=__doc__)
    ap.add_argument("cmd", choices=["plan", "download", "field", "embed", "fit", "fit-noise", "ablate", "evaluate"])
    ap.add_argument("what", nargs="?", default="clean", help="for embed: which set")
    ap.add_argument("--config", type=Path, default=Path("backend/config/audio.yaml"))
    ap.add_argument("--root", type=Path, default=Path("."), help="repo root")
    ap.add_argument("--limit", type=int, help="download only the first N recordings (try this first)")
    a = ap.parse_args(argv)
    import yaml

    from ooty_audio import data

    cfg, root = yaml.safe_load(a.config.read_text()), a.root.resolve()
    if a.cmd == "embed":
        from ooty_audio.embed import embed

        with contextlib.redirect_stdout(sys.stderr):  # keep stdout pure JSON
            res = embed(cfg, root, a.what)
    elif a.cmd in ("fit", "fit-noise", "ablate", "evaluate"):
        from ooty_audio import run

        res = {"fit": run.fit, "fit-noise": run.fit_noise, "ablate": run.ablate, "evaluate": run.evaluate}[a.cmd](
            cfg, root
        )
    elif a.cmd == "field":
        from ooty_audio import field

        m = field.download(cfg, root)
        res = m.groupby(["split", "group"]).size().unstack(fill_value=0).to_dict("index")
    elif a.cmd == "plan":
        p = data.plan(cfg, root)
        keep = p[p.skipped == ""]
        res = {"recordings": len(keep), "gigabytes": round(keep.bytes.sum() / 1e9, 2)}
        res["skipped"] = p[p.skipped != ""].skipped.value_counts().to_dict()
        res["by_side"] = keep.groupby(["group", "split"]).size().unstack(fill_value=0).to_dict("index")
    else:
        m = data.download(cfg, root, a.limit)
        res = {"recordings": int(m.error.isna().sum()), "gigabytes": round(m.bytes.sum() / 1e9, 2)}
        res["failed"] = m.error.value_counts().to_dict()
        res["copies"] = int(m["copy"].sum())
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

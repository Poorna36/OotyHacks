"""python -m ooty_models_stub export … | check [--real] …"""

import argparse
import sys
import tempfile
from pathlib import Path


def check(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m ooty_models_stub check")
    ap.add_argument("--real", action="store_true", help="check the ML owner's ooty_models instead of the stub")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--gold-ml", type=Path, default=Path("data/gold/ml"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from ooty_models_stub.contract import ContractFailed, _report, run_checks

    if a.real:
        import ooty_models as mod

        models = mod.Models()
    else:
        import ooty_models_stub as mod

        models = mod.StubModels()
    with tempfile.TemporaryDirectory() as td:
        try:
            out = run_checks(models, mod, a.models_dir, a.gold_ml, Path(td) / "work", a.device)
        except ContractFailed as e:
            print(e, file=sys.stderr)
            print("contract FAILED", file=sys.stderr)
            return 1
    print(_report(out))
    print("contract ok")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        from ooty_models_stub.parity import write

        print(f"wrote {write()}")
        sys.exit(0)
    from ooty_models_stub.export import main

    sys.exit(main())

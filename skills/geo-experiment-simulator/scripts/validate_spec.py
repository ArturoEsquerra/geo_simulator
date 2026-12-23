#!/usr/bin/env python3
"""Check a spec JSON before spending minutes on a simulation.

    python3 -P scripts/validate_spec.py SPEC.json [--show] [--skip-geox]

Exit 0  the spec can be run; a summary of what it will produce is printed.
Exit 2  one actionable error is printed to stderr. Fix the spec and re-run.

This imports neither geo_simulator nor Meridian GeoX, so it returns instantly
and works before any environment exists. Always run it before run_experiment.py.

--skip-geox validate as a simulate-only run (no GeoX design or analysis), which
            relaxes GeoX's rules on test and pre-period length.
--show      print the fully resolved spec as JSON instead of the summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_lib  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--show", action="store_true", help="print the resolved spec as JSON")
    ap.add_argument("--skip-geox", "--no-geox", dest="skip_geox", action="store_true",
                    help="validate as a simulate-only run (same flag as run_experiment.py)")
    args = ap.parse_args()

    try:
        spec = spec_lib.load_spec(args.spec, geox=not args.skip_geox)
    except spec_lib.SpecError as err:
        print(f"SPEC ERROR: {err}", file=sys.stderr)
        return 2

    if args.show:
        print(json.dumps(spec, indent=2, default=str))
        return 0

    lines = spec_lib.describe(spec, geox=not args.skip_geox)
    print(f"OK - can be run: {lines[0]}")
    for line in lines[1:]:
        print(line)
    if spec["_inputs"]:
        print("  input files  " + ", ".join(Path(p).name for p in spec["_inputs"]))
    if spec["_warnings"]:
        print("\nNOTES (pass these on to the user):")
        for w in spec["_warnings"]:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

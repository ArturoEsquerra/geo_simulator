#!/usr/bin/env python3
"""Write a DEMO file in Google's GMA format, for trying the GMA workflow.

    python3 -P scripts/make_demo_gma.py --country US --markets 120 --out gma_demo.csv

The columns are Google's (PostCode, CountryCode, Gma, GeoName), but the groups
are this package's own population-weighted clusters, NOT Google's real GMAs.
Use it to test a workflow; for real work, use the GMA file Google provides.

Like real exports, the file has numeric PostCodes (leading zeros lost) and
leaves some zips out (--drop, default 3%), which the simulator must cope with.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--country", default="US")
    ap.add_argument("--markets", type=int, default=120)
    ap.add_argument("--drop", type=float, default=0.03, help="share of zips left out of the file")
    ap.add_argument("--out", default="gma_demo.csv")
    args = ap.parse_args()

    import pandas as pd
    from geo_simulator import GeoSimulator, SimulationConfig

    res = GeoSimulator(SimulationConfig(country=args.country, geo_grain="cluster", n_clusters=args.markets,
                                        n_pre_periods=2, n_test_periods=1)).run()
    members = res.membership.sample(frac=1 - args.drop, random_state=0).sort_values("zip")
    numeric = members["zip"].str.isdigit().all()
    frame = pd.DataFrame({
        "PostCode": members["zip"].astype(int) if numeric else members["zip"],
        "CountryCode": res.country_code,
        "Gma": 200000 + pd.factorize(members["geo"])[0],
        "GeoName": members["geo"].to_numpy(),
    })
    frame.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(frame):,} postal codes in {frame['Gma'].nunique()} demo markets "
          f"(DEMO data in Google's format, not real GMAs).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

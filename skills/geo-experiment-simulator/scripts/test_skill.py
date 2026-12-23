#!/usr/bin/env python3
"""Fast regression tests for the skill (no GeoX run, a few seconds).

    python3 -P scripts/test_skill.py            # spec rules, notebook generation, shipped examples
    python3 -P scripts/test_skill.py --e2e      # also one tiny real run on toy units (needs the env, ~1 minute)

Run it with the environment's python (see ensure_env.sh) so the drift checks can import geo_simulator;
without it those checks are skipped and the rest still run.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import spec_lib  # noqa: E402

BASE = {"country": "US", "lift": {"lift": 0.05}}
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def spec(**over):
    raw = copy.deepcopy(BASE)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def rejects(raw, *needles, geox=True):
    try:
        spec_lib.normalize(raw, geox=geox)
    except spec_lib.SpecError as err:
        text = str(err).lower()
        missing = [n for n in needles if n.lower() not in text]
        assert not missing, f"error {str(err)!r} does not mention {missing}"
        return
    raise AssertionError(f"expected a SpecError mentioning {needles}, but the spec was accepted")


def accepts(raw, geox=True):
    return spec_lib.normalize(raw, geox=geox)


# ---------------------------------------------------------------------------- spec rules
@test
def minimal_spec_gets_defaults():
    s = accepts(BASE)
    assert s["geography"]["grain"] == "cluster" and s["time"]["n_pre_periods"] == 90
    assert s["treatment"]["mode"] == "design" and s["analysis"]["alpha"] == 0.1


@test
def country_and_lift_are_required():
    rejects({"lift": {"lift": 0.05}}, "country")
    rejects({"country": "US"}, "lift")


@test
def typos_are_corrected():
    rejects(spec(geography={"grian": "cluster"}), "grain")
    rejects(spec(lift={"lift": 0.05, "shpe": "constant"}), "shape")
    rejects({**BASE, "tiem": {}}, "time")


@test
def values_are_range_checked():
    rejects(spec(lift={"lift": 0.05, "shape": "wobbly"}), "shape")
    rejects(spec(contamination={"share": 1.5}), "share")
    rejects(spec(analysis={"alpha": 0.9}), "alpha")
    rejects(spec(time={"n_test_periods": 0}), "n_test_periods")


@test
def geox_needs_three_times_the_test_length_in_history():
    rejects(spec(time={"n_pre_periods": 60, "n_test_periods": 28}), "3", "28")
    accepts(spec(time={"n_pre_periods": 84, "n_test_periods": 28}))
    accepts(spec(time={"n_pre_periods": 60, "n_test_periods": 28}, treatment={"n_geos": 3}), geox=False)  # simulate-only: no such rule


@test
def geox_needs_two_test_periods():
    rejects(spec(time={"n_pre_periods": 90, "n_test_periods": 1}), "2")


@test
def weekly_rules():
    s = accepts(spec(time={"granularity": "week", "n_pre_periods": 52, "n_test_periods": 8, "n_cooldown_periods": 4,
                           "start_date": "2024-01-03"}))
    assert s["_geox_granularity"].lower().startswith("week") and s["_test_days"] == 56
    rejects(spec(time={"granularity": "week", "n_pre_periods": 20, "n_test_periods": 8}), "3")


@test
def removed_buffer_field_explains_itself():
    rejects(spec(contamination={"share": 0.2, "buffer": True}), "buffer", "no longer")


@test
def treatment_modes_are_inferred():
    assert accepts(BASE)["treatment"]["mode"] == "design"
    assert accepts(spec(treatment={"n_geos": 3}))["treatment"]["mode"] == "random"
    s = accepts(spec(treatment={"geos": ["Ohio", "Texas"], "level": "state"}))
    assert s["treatment"]["mode"] == "explicit" and s["treatment"]["geos"] == ["Ohio", "Texas"]


@test
def design_mode_cannot_be_forced_into_impossible_levels():
    rejects(spec(geography={"grain": "city"}, treatment={"mode": "design", "level": "state"}), "state")


@test
def lift_warnings_are_raised_not_hidden():
    s = accepts(spec(lift={"lift": 0.005}))
    assert any("detect" in w.lower() or "small" in w.lower() for w in s["_warnings"]), s["_warnings"]


@test
def description_mentions_the_essentials():
    text = "\n".join(spec_lib.describe(accepts(BASE)))
    assert "GeoX" in text and "+5.0%" in text and "90 days" in text
    skip = "\n".join(spec_lib.describe(accepts(spec(treatment={"n_geos": 3}), geox=False), geox=False))
    assert "simulate only" in skip.lower()


@test
def relative_file_paths_resolve_next_to_the_spec():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "gma.csv").write_text("PostCode,CountryCode,Gma,GeoName\n10001,US,1,New York\n")
        (tmp / "s.json").write_text(json.dumps(spec(geography={"grain": "cluster", "mapping": {"file": "gma.csv", "format": "gma"}})))
        raw = spec_lib.read_raw(str(tmp / "s.json"))
        assert Path(raw["geography"]["mapping"]["file"]).resolve() == (tmp / "gma.csv").resolve()


@test
def gma_file_must_match_the_country():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "gma.csv"
        f.write_text("PostCode,CountryCode,Gma,GeoName\n10001,US,1,New York\n")
        rejects(spec(country="Mexico", geography={"grain": "cluster", "mapping": {"file": str(f), "format": "gma"}}), "MX")
        rejects(spec(geography={"grain": "cluster", "mapping": {"file": str(f.with_name("nope.csv")), "format": "gma"}}), "no such file")


@test
def gma_file_header_is_checked():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "bad.csv"
        f.write_text("zip,market\n10001,1\n")
        rejects(spec(geography={"grain": "cluster", "mapping": {"file": str(f), "format": "gma"}}), "PostCode")


# ---------------------------------------------------------------------------- drift against the package
@test
def allowed_keys_match_the_package():
    try:
        import dataclasses
        import geo_simulator as gs
    except ImportError:
        print("      (skipped: geo_simulator is not importable here)")
        return
    pairs = [(spec_lib.BASELINE_KEYS, gs.BaselineConfig), (spec_lib.NOISE_KEYS, gs.NoiseConfig),
             (spec_lib.LIFT_KEYS, gs.LiftConfig), (spec_lib.CONTAMINATION_KEYS, gs.ContaminationConfig)]
    for keys, cls in pairs:
        fields = {f.name for f in dataclasses.fields(cls)}
        assert keys == fields, (f"{cls.__name__}: spec keys differ from the package. "
                                f"only in spec: {sorted(keys - fields)}; only in package: {sorted(fields - keys)}")


# ---------------------------------------------------------------------------- shipped examples and the notebook
@test
def every_shipped_example_validates():
    paths = sorted((ROOT / "resources" / "examples").glob("*.json"))
    assert len(paths) >= 5, "examples are missing"
    for p in paths:
        spec_lib.load_spec(str(p))


@test
def notebook_is_generated_and_parses():
    import ast
    import make_notebook
    for p in sorted((ROOT / "resources" / "examples").glob("*.json")):
        nb = make_notebook.build(spec_lib.read_raw(str(p)), None)
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                try:
                    ast.parse("".join(cell["source"]))
                except SyntaxError as err:
                    raise AssertionError(f"{p.name}: cell {i} does not parse: {err}")
        text = json.dumps(nb)
        assert "spec_lib.py" in text and "def run_worlds" in text, f"{p.name}: engine not inlined"
        if json.loads(p.read_text()).get("geography", {}).get("mapping"):
            assert "gma_demo.csv" in text, f"{p.name}: GMA file is not embedded"


@test
def notebook_embeds_input_files_and_rewrites_paths():
    import make_notebook
    nb = make_notebook.build(spec_lib.read_raw(str(ROOT / "resources" / "examples" / "03_google_gma_markets.json")), None)
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert '"file": "gma_demo.csv"' in src and str(ROOT) not in src, "absolute paths leaked into the notebook"


# ---------------------------------------------------------------------------- optional end-to-end run
def e2e():
    """A tiny real run on toy units: proves the whole pipeline (needs geo_simulator + meridian-geox)."""
    import subprocess
    import pandas as pd
    import numpy as np
    rng = np.random.default_rng(0)
    n = 24
    units = pd.DataFrame({"geo": [f"Town {i:02d}" for i in range(n)], "state": [f"State {i % 6}" for i in range(n)],
                          "population": rng.integers(80_000, 900_000, n), "latitude": rng.uniform(30, 45, n),
                          "longitude": rng.uniform(-110, -80, n)})
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        units.to_csv(tmp / "units.csv", index=False)
        raw = {"name": "toy", "country": "US", "seed": 1, "geography": {"grain": "city", "units_file": "units.csv"},
               "time": {"n_pre_periods": 84, "n_test_periods": 14, "n_cooldown_periods": 0}, "daily_conversions": 20000,
               "lift": {"lift": 0.08}}
        (tmp / "toy.json").write_text(json.dumps(raw))
        proc = subprocess.run([sys.executable, "-P", str(HERE / "run_experiment.py"), str(tmp / "toy.json"), "--outdir", str(tmp / "out"), "--quiet"],
                              capture_output=True, text=True, timeout=900)
        print(proc.stdout[-1500:])
        assert proc.returncode in (0, 3), proc.stderr[-1500:]  # 3 = GeoX refused the design, which is a valid answer
        if proc.returncode == 0:
            names = {p.name for p in (tmp / "out").iterdir()}
            for needed in ("toy_panel.csv", "toy_ANSWER_KEY.json", "toy_analyst_brief.json"):
                assert needed in names, f"missing {needed}: {sorted(names)}"
            panel = pd.read_csv(tmp / "out" / "toy_panel.csv")
            assert not {c for c in panel.columns if "true" in c.lower() or "counterfactual" in c.lower() or "expected" in c.lower()}, \
                "the analyst panel must not contain truth columns"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true", help="also run one tiny real experiment")
    args = ap.parse_args()
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"  ok    {fn.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}")
            traceback.print_exc(limit=3)
    if args.e2e:
        try:
            e2e()
            print("  ok    e2e")
        except Exception:  # noqa: BLE001
            failed += 1
            print("  FAIL  e2e")
            traceback.print_exc(limit=3)
    print(f"\n{len(TESTS) + int(args.e2e) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

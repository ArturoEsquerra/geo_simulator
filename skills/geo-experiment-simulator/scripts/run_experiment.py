#!/usr/bin/env python3
"""Run a geo-experiment spec end to end: simulate, design, inject, measure, score.

    python3 -P scripts/run_experiment.py SPEC.json --outdir OUT [--worlds N] [--skip-geox] [--quiet]

Pipeline (the order that keeps the test honest):

  1. simulate the world with NO effect                     (geo_simulator)
  2. design the test on the pre-period only                (Meridian GeoX)
  3. inject the true effect into exactly those units       (the world is unchanged)
  4. measure the test, and the cooldown, with GeoX
  5. score the estimate against the known truth

Optional: ``analysis.worlds`` repeats 1-5 over many random worlds (false-alarm
rate, power, coverage); ``analysis.design_sweep`` maps how the minimum detectable
lift changes with the test length and the share of conversions treated.

Exit codes: 0 ok | 2 bad spec | 3 GeoX refused to design the test | 1 other error.

The ``Experiment`` class is importable: the generated Colab notebook runs the
same code, so a notebook and a script can never disagree.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime
import difflib
import gzip
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_lib  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

CACHE_DIR = Path.home() / ".cache" / "geo-experiment-simulator"


class DesignRefused(RuntimeError):
    """Meridian GeoX found no treatment group its controls can track well enough."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def pct(x: float, digits: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{digits}%}"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, (set, tuple)):
        return sorted(obj) if isinstance(obj, set) else list(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def encode_file(path: str, limit_mb: float = 25.0) -> Optional[str]:
    """gzip + base64 of a small input file, for embedding in a notebook."""
    raw = Path(path).read_bytes()
    if len(raw) > limit_mb * 1e6:
        return None
    return base64.b64encode(gzip.compress(raw, 9)).decode()


def _geox():
    try:
        import meridian_geox as geox
    except ImportError as err:  # pragma: no cover - environment problem
        raise RuntimeError("Meridian GeoX is not installed. Run scripts/ensure_env.sh, or "
                           "pip install meridian-geox.") from err
    return geox


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

class Experiment:
    """One geo experiment, built from a normalised spec.

    Stage methods can be called one at a time (the notebook does) or all at
    once with ``run_all``. State is kept on the instance.
    """

    def __init__(self, spec: dict, use_geox: bool = True, log: Callable[[str], None] = print):
        import geo_simulator  # noqa: F401  (fail early with a clear error)

        self.spec = spec
        self.use_geox = use_geox
        self.log = log
        self.warnings: list[str] = list(spec["_warnings"])
        self.inputs: dict[str, Any] = {}
        self.baseline = None        # world with no effect (and no treatment effect)
        self.world = None           # the same world with the true effect injected
        self.design = None          # GeoX design used for the headline analysis
        self.design_relaxed = False
        self.group: list[str] = []  # treated units, in the analysis unit
        self.estimates: dict[str, dict] = {}
        self.analyses: dict[str, Any] = {}
        self.scorecard: Optional[pd.DataFrame] = None
        self.worlds_df: Optional[pd.DataFrame] = None
        self.sweep_df: Optional[pd.DataFrame] = None
        self._panels: dict[int, pd.DataFrame] = {}
        self._t0 = time.time()

    # -- convenience --------------------------------------------------------
    @property
    def unit(self) -> str:
        """Column that identifies a unit in the analysis panel."""
        return self.spec["_analysis_unit"]

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def say(self, message: str) -> None:
        self.log(f"[{time.time() - self._t0:5.0f}s] {message}")

    def panel(self, result) -> pd.DataFrame:
        """The result aggregated to the analysis unit (cached per result)."""
        key = id(result)
        if key not in self._panels:
            self._panels[key] = result.aggregate(self.unit)
        return self._panels[key]

    def share_of(self, result, units) -> float:
        """Share of pre-period conversions held by ``units`` (analysis unit)."""
        p = self.panel(result)
        pre = p[p["period"] == "pre"]
        return float(pre.loc[pre[self.unit].isin(set(units)), "conversions"].sum() / pre["conversions"].sum())

    # -- inputs ----------------------------------------------------------------
    def load_inputs(self) -> None:
        from geo_simulator import load_gma_mapping

        g, h = self.spec["geography"], self.spec.get("history")
        if "mapping" in g:
            m = g["mapping"]
            if m["format"] == "gma":
                self.inputs["mapping"] = load_gma_mapping(m["file"])
            else:
                frame = pd.read_csv(m["file"], dtype=str, keep_default_na=False)
                frame.columns = [c.strip().lower() for c in frame.columns]
                self.inputs["mapping"] = frame
        if "units_file" in g:
            self.inputs["units"] = pd.read_csv(g["units_file"], dtype={"geo": str, "state": str})
        if h:
            if h.get("source") == "geolift_sample":
                self.inputs["history"] = _geolift_sample()
            else:
                self.inputs["history"] = pd.read_csv(h["file"])

    # -- configs ---------------------------------------------------------------
    def lift_config(self, lift: Optional[float] = None):
        from geo_simulator import LiftConfig

        lf = {k: v for k, v in self.spec["lift"].items() if k in spec_lib.LIFT_KEYS}
        if lift is not None:
            lf["lift"] = lift
        return LiftConfig(**lf)

    def contamination_config(self):
        from geo_simulator import ContaminationConfig

        c = self.spec["contamination"]
        return ContaminationConfig(**{k: c[k] for k in ("share", "n_neighbors", "bandwidth_km", "max_distance_km")
                                      if k in c})

    def make_config(self, seed: Optional[int] = None):
        """SimulationConfig for the world with NO effect (the pre-design baseline)."""
        from geo_simulator import (BaselineConfig, CalibrationConfig, GeographyConfig, LiftConfig, NoiseConfig,
                                   SimulationConfig, TreatmentConfig)

        s, g, t, tr = self.spec, self.spec["geography"], self.spec["time"], self.spec["treatment"]
        geography = GeographyConfig(**{k: g[k] for k in ("state_population", "postal_file", "city_min_distance_km",
                                                         "min_state_share", "cluster_seed") if k in g})
        if "mapping" in self.inputs:
            geography = dataclasses.replace(geography, custom_clusters=self.inputs["mapping"])
        if "units" in self.inputs:
            geography = dataclasses.replace(geography, custom_geography=self.inputs["units"])
        calibration = None
        if "history" in self.inputs:
            h = s["history"]
            calibration = CalibrationConfig(self.inputs["history"], date_col=h["date_col"], geo_col=h["geo_col"],
                                            value_col=h["value_col"], **({"min_mean": h["min_mean"]} if "min_mean" in h else {}))
        baseline = {k: v for k, v in s["baseline"].items()}
        if "shocks" in baseline:
            baseline["shocks"] = [tuple(x) for x in baseline["shocks"]]
        if "weekly_pattern" in baseline:
            baseline["weekly_pattern"] = tuple(baseline["weekly_pattern"])
        if tr["mode"] == "explicit":
            treatment = TreatmentConfig(treatment_geos=tr["geos"], treatment_level=tr["level"])
        elif tr["mode"] == "random":
            treatment = TreatmentConfig(n_treatment_geos=tr["n_geos"], treatment_level=tr["level"],
                                        exclude_extremes=tr["exclude_extremes"])
        else:  # design: GeoX chooses; this placeholder draw is replaced after the design
            treatment = TreatmentConfig(treatment_level=tr["level"])
        return SimulationConfig(
            country=s["country"], geo_grain=g["grain"], n_cities=g["n_cities"], n_clusters=g["n_clusters"],
            granularity=t["granularity"], start_date=t["start_date"], n_pre_periods=t["n_pre_periods"],
            n_test_periods=t["n_test_periods"], n_cooldown_periods=t["n_cooldown_periods"],
            daily_conversions=s["daily_conversions"], seed=s["seed"] if seed is None else seed,
            lift=LiftConfig(lift=0.0), treatment=treatment, baseline=BaselineConfig(**baseline),
            noise=NoiseConfig(**s["noise"]), geography=geography, calibration=calibration)

    # -- stage 1: the world ------------------------------------------------------
    def simulate_baseline(self):
        from geo_simulator import GeoSimulator

        try:
            self.baseline = GeoSimulator(self.make_config()).run()
        except ValueError as err:
            raise spec_lib.SpecError(self._explain_value_error(str(err))) from err
        self.say(f"world simulated: {len(self.baseline.geography):,} {self.baseline.geo_column} units, "
                 f"{self.spec['_n_periods']} periods")
        if self.baseline.calibration is not None:
            weak = [p for p, row in self.baseline.calibration.report.iterrows() if "WEAKLY" in str(row.get("note", ""))]
            if weak:
                self.warn("Calibration: " + ", ".join(weak) + " are weakly identified by this history "
                          "(see the calibration report).")
        return self.baseline

    def _explain_value_error(self, message: str) -> str:
        """Turn a package error into one the user can act on (with name suggestions)."""
        if not message.startswith("Unknown treatment geos"):
            return message
        from geo_simulator.geography import build_geography

        cfg = self.make_config()
        try:
            _, units, _ = build_geography(cfg.country, cfg.geo_grain, cfg.geography, n_cities=cfg.n_cities,
                                          n_clusters=cfg.n_clusters)
            names = sorted(set(units["geo"]) | set(units["state"]))
        except Exception:  # noqa: BLE001 - suggestions are a courtesy
            names = []
        wanted = self.spec["treatment"].get("geos", [])
        near = {w: difflib.get_close_matches(w, names, n=3, cutoff=0.5) for w in wanted}
        hints = "; ".join(f"'{w}' -> {m}" if m else f"'{w}' -> no close match" for w, m in near.items())
        examples = "; ".join(names[:4])
        return (f"{message}. Closest names: {hints}. Names are written as in the geography file "
                f"(e.g. {examples}). With treatment.level 'state' use state names.")

    def simulate_world(self, seed: Optional[int] = None):
        """Another random world with the same units, baseline and noise settings."""
        from geo_simulator import GeoSimulator

        cfg = dataclasses.replace(self.baseline.config, seed=self.baseline.config.seed if seed is None else seed)
        return GeoSimulator(cfg, geography=self.baseline.geography, membership=self.baseline.membership).run()

    # -- stage 2: GeoX design -----------------------------------------------------
    def geox_data(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.rename(columns={self.unit: "location"})[["date", "location", "conversions"]]
        return out.assign(conversions=lambda d: d["conversions"].astype(float))

    def design_config(self, geox, periods: int, min_r2: float, seed: int):
        gran = getattr(geox.TimeGranularity, self.spec["_geox_granularity"])
        return geox.DesignConfig(
            experiment_duration=datetime.timedelta(days=periods * self.spec["_period_days"]),
            design_output_count=1, seed=seed, alpha=self.spec["analysis"]["alpha"], min_r2=min_r2,
            time_granularity=gran)

    def geox_design(self, result, treatment=None, drop=(), max_share: Optional[float] = None,
                    test_periods: Optional[int] = None, seed: Optional[int] = None):
        """Design a test with GeoX on the pre-period of ``result`` only.

        Args:
            treatment: use this treatment group instead of GeoX's own choice
                (the design object is then just the machinery for inference).
            drop: units left out of the test entirely (buffer zones).
            max_share: cap on the share of conversions treated.
            test_periods: test length; defaults to the spec's.

        Raises:
            DesignRefused: when no group meets GeoX's minimum pre-period fit and
                GeoX was asked to choose.
        """
        geox = _geox()
        t, tr, an = self.spec["time"], self.spec["treatment"], self.spec["analysis"]
        seed = self.spec["seed"] if seed is None else seed
        test_periods = test_periods or t["n_test_periods"]
        panel = self.panel(result)
        pre = self.geox_data(panel[(panel["period"] == "pre") & ~panel[self.unit].isin(set(drop))])
        if max_share is None:
            if treatment is None:
                max_share = tr["max_conversions_percent"]
            else:
                # Placebo groups are drawn up to this size: keep them close to the real treatment.
                share = float(pre.loc[pre["location"].isin(set(treatment)), "conversions"].sum() / pre["conversions"].sum())
                max_share = float(min(0.5, max(0.05, 2 * share)))
        constraints = geox.Constraints(max_conversions_percent=max_share)

        def attempt(min_r2: float):
            ds = geox.run_design(pre, self.design_config(geox, test_periods, min_r2, seed), constraints)
            return ds.designs[ds.design_metrics["design_id"].iloc[0]]

        try:
            design = attempt(an["min_r2"])
        except ValueError as err:
            refused = "min R2" in str(err)
            if not refused:
                raise
            if treatment is None:
                raise DesignRefused(
                    f"GeoX could not find any treatment group of at most {max_share:.0%} of conversions whose "
                    f"controls track it with R2 >= {an['min_r2']}. Try a longer history, a larger treated share, "
                    "less noise, or (knowingly) a lower analysis.min_r2.") from err
            design = attempt(0.0)
            self.design_relaxed = True
            self.warn(f"GeoX would not have chosen this treatment group (no group meets R2 >= {an['min_r2']}): it was "
                      "analysed anyway. Treat the intervals with caution.")
        if treatment is not None:
            cell = dataclasses.replace(design.designs["cell_1"], treatment_geos=set(treatment))
            usable = set(pre["location"]) - set(design.excluded_geos)
            missing = set(treatment) - usable
            if missing:
                self.warn("GeoX's data-quality checks excluded " + ", ".join(sorted(missing)) + " from the design.")
            design = dataclasses.replace(design, designs={"cell_1": cell}, control_geos=usable - set(treatment))
        return design

    def analysis_group(self, result) -> list[str]:
        """Treated units in the analysis unit (states for the zip grain)."""
        if self.spec["geography"]["grain"] == "zip":
            return sorted(result.treatment_geos)
        return sorted(result.treated_geos)

    def design_test(self):
        """Choose the treatment group and build the GeoX design for it."""
        mode = self.spec["treatment"]["mode"]
        if mode == "design":
            self.design = self.geox_design(self.baseline)
            self.group = sorted(self.design.designs["cell_1"].treatment_geos)
        else:
            self.group = self.analysis_group(self.baseline)
            self.design = self.geox_design(self.baseline, treatment=self.group)
        cell = self.design.designs["cell_1"]
        self.say(f"test designed: {len(self.group)} treated {self.unit} units = "
                 f"{self.share_of(self.baseline, self.group):.1%} of conversions; "
                 f"GeoX minimum detectable lift {cell.minimum_detectable_effect:.2%}")
        return self.design

    # -- stage 3: inject --------------------------------------------------------------
    def inject(self, lift: Optional[float] = None):
        """The baseline world with the true effect (and contamination) injected."""
        tr = self.spec["treatment"]
        # GeoX's own choice, or the units / states exactly as named or drawn.
        geos = self.group if tr["mode"] == "design" else list(self.baseline.treatment_geos)
        world = self.baseline.with_treatment(geos, treatment_level=tr["level"], lift=self.lift_config(lift),
                                             contamination=self.contamination_config())
        if lift is None:
            self.world = world
            t = world.ground_truth()
            self.say(f"effect injected: configured {pct(t['configured_lift'])}, landed in treated units "
                     f"{pct(t['realized_lift'])}, {t['incremental_conversions']:+,.0f} incremental conversions")
        return world

    # -- stage 4: measure ----------------------------------------------------------------
    def receivers(self, world) -> set[str]:
        """Control units that received some of the leaked effect (candidates for a buffer)."""
        spill = world.spill_in.sum(axis=1) > 0
        control = world.treated_unit < 0
        geo = world.geography
        col = "state" if self.spec["geography"]["grain"] == "zip" else "geo"
        return set(geo.loc[spill & control, col]) - set(self.group)

    def measure(self, result, design, window: str = "test", drop=()) -> dict:
        """Measure one window with GeoX. ``window='cooldown'`` measures the period after the test."""
        geox = _geox()
        t, an = self.spec["time"], self.spec["analysis"]
        panel = self.panel(result)
        panel = panel[~panel[self.unit].isin(set(drop))]
        pre_n, test_n = t["n_pre_periods"], t["n_test_periods"]
        extra: dict[str, Any] = {}
        if window == "cooldown":
            start, end = result.periods[pre_n + test_n], result.periods[-1]
            extra["pretest_end_date"] = result.periods[pre_n - 1]      # fit on the pre-period only
            panel = panel[panel["period"] != "test"]
        else:
            start, end = result.periods[pre_n], result.periods[pre_n + test_n - 1]
            panel = panel[panel["period"] != "cooldown"]
        analysis = geox.analyze(self.geox_data(panel), geox.AnalysisConfig(
            design=design, analysis_start_date=start, analysis_end_date=end, alpha=an["alpha"], **extra))
        m = analysis.results["cell_1"]
        return {"estimate": float(m.percent_lift.point_estimate), "lower": float(m.percent_lift.lower_bound),
                "upper": float(m.percent_lift.upper_bound), "incremental": float(m.lift.point_estimate),
                "p_value": float(m.lift.p_value), "analysis": analysis}

    def measure_all(self):
        """Headline test analysis, cooldown analysis and (with leakage) the buffer comparison."""
        c, t = self.spec["contamination"], self.spec["time"]
        world = self.world
        buffered = None
        if c["share"] > 0 and self.spec["lift"]["lift"] != 0:
            recv = self.receivers(world)
            if recv:
                try:
                    bdesign = self.geox_design(self.baseline, treatment=self.group, drop=recv)
                    buffered = (bdesign, recv)
                except DesignRefused:
                    self.warn("A buffer design was not possible: removing the controls that received the leaked "
                              "effect leaves too few to track the treated units.")
        self.estimates["test"] = self.measure(world, self.design)
        self.say(f"GeoX test analysis: {pct(self.estimates['test']['estimate'])} "
                 f"[{pct(self.estimates['test']['lower'])}, {pct(self.estimates['test']['upper'])}]")
        if buffered is not None:
            bdesign, recv = buffered
            self.estimates["test_buffer"] = self.measure(world, bdesign, drop=recv)
            self.estimates["test_buffer"]["n_dropped"] = len(recv)
            self.say(f"GeoX with a buffer ({len(recv)} contaminated controls removed): "
                     f"{pct(self.estimates['test_buffer']['estimate'])}")
        if t["n_cooldown_periods"] >= 2:
            self.estimates["cooldown"] = self.measure(world, self.design, window="cooldown")
        elif t["n_cooldown_periods"] == 1:
            self.warn("A 1-period cooldown is too short for GeoX to analyse; only the test was measured.")
        for key, est in self.estimates.items():
            self.analyses[key] = est.pop("analysis")
        return self.estimates

    # -- stage 5: score --------------------------------------------------------------------
    def verdict(self, landed: float, est: dict) -> str:
        """One plain-language reading of a GeoX estimate against what really landed."""
        sig = not (est["lower"] <= 0 <= est["upper"])
        covers = est["lower"] <= landed <= est["upper"]
        mde = None if self.design is None else self.design.designs["cell_1"].minimum_detectable_effect
        if abs(landed) < 5e-4:
            return "false alarm: GeoX reports an effect where there is none" if sig \
                else "correct: no effect found"
        if not sig:
            tail = "and the interval contains the truth" if covers else "and the interval does not contain the truth"
            if mde is not None and abs(landed) < mde:
                return (f"inconclusive, as expected: the effect ({pct(landed)}) is below the test's minimum "
                        f"detectable lift ({mde:.2%}); {tail}")
            return f"missed: the interval includes zero, {tail}"
        if np.sign(est["estimate"]) != np.sign(landed):
            return "wrong direction"
        return "detected, and the interval contains the truth" if covers \
            else "detected, but the interval misses the truth"

    @staticmethod
    def point_inside(est: dict) -> bool:
        return est["lower"] <= est["estimate"] <= est["upper"]

    def score(self) -> pd.DataFrame:
        gt = self.world.ground_truth()
        rows = []
        labels = {"test": "test", "test_buffer": "test, buffer zone", "cooldown": "cooldown"}
        for key, est in self.estimates.items():
            prefix = "cooldown_" if key == "cooldown" else ""
            landed = gt[prefix + "realized_lift"]
            verdict = self.verdict(landed, est)
            if not self.point_inside(est):
                verdict += " [GeoX's point estimate lies outside its own interval]"
                self.warn("In at least one window GeoX's point estimate fell outside its own interval. The interval is "
                          "adjusted by placebo tests on the control units; when those placebos are systematically off "
                          "in the test window (the controls drifted), it shifts away from the point estimate. Read the "
                          "interval, and treat the estimate with caution.")
            rows.append({
                "window": labels[key], "true total effect": gt[prefix + "total_lift"], "landed in treated units": landed,
                "identifiable": gt[prefix + "identifiable_lift"], "GeoX estimate": est["estimate"],
                "interval low": est["lower"], "interval high": est["upper"],
                "true incremental": gt[prefix + "incremental_conversions"], "GeoX incremental": est["incremental"],
                "error vs landed (pp)": 100 * (est["estimate"] - landed),
                "point inside interval": self.point_inside(est), "verdict": verdict})
        self.scorecard = pd.DataFrame(rows).set_index("window")
        return self.scorecard

    # -- many worlds ------------------------------------------------------------------------
    def run_worlds(self, n: int) -> pd.DataFrame:
        """Repeat design -> inject -> measure over ``n`` random worlds, with and without the effect."""
        tr = self.spec["treatment"]
        rows, skipped = [], 0
        for i in range(n):
            seed = self.spec["seed"] + 1_000 + i
            w = self.simulate_world(seed)
            try:
                if tr["mode"] == "design":
                    design = self.geox_design(w, seed=seed)
                    group = sorted(design.designs["cell_1"].treatment_geos)
                else:
                    group = self.analysis_group(w)
                    design = self.geox_design(w, treatment=group, seed=seed)
            except DesignRefused:
                skipped += 1
                continue
            geos = group if tr["mode"] == "design" else list(w.treatment_geos)
            for lift in (0.0, self.spec["lift"]["lift"]):
                res = w.with_treatment(geos, treatment_level=tr["level"], lift=self.lift_config(lift),
                                       contamination=self.contamination_config())
                est = self.measure(res, design)
                landed = res.ground_truth()["realized_lift"]
                rows.append({"world": i, "true lift": lift, "landed": landed, "estimate": est["estimate"],
                             "error": est["estimate"] - landed, "covers": est["lower"] <= landed <= est["upper"],
                             "significant": not (est["lower"] <= 0 <= est["upper"]),
                             "width": est["upper"] - est["lower"]})
            self._panels.clear()
            if (i + 1) % 5 == 0 or i + 1 == n:
                self.say(f"worlds: {i + 1}/{n} done")
        if skipped:
            self.warn(f"{skipped} of {n} worlds were skipped because GeoX found no acceptable design in them.")
        self.worlds_df = pd.DataFrame(rows)
        return self.worlds_df

    def worlds_summary(self) -> pd.DataFrame:
        df = self.worlds_df
        out = df.groupby("true lift").agg(
            worlds=("world", "nunique"),
            **{"average error (pp)": ("error", lambda e: 100 * e.mean()),
               "typical error (pp)": ("error", lambda e: 100 * np.sqrt((e ** 2).mean())),
               "interval contains the truth": ("covers", "mean"), "called significant": ("significant", "mean"),
               "interval width (pp)": ("width", lambda w: 100 * w.mean())})
        out.index = [f"{v:+.1%}" for v in out.index]
        return out

    # -- design sweep -------------------------------------------------------------------------
    def run_design_sweep(self) -> pd.DataFrame:
        """How the minimum detectable lift changes with test length and the share treated."""
        sw, t, tr = self.spec["analysis"]["design_sweep"], self.spec["time"], self.spec["treatment"]
        shares = sw.get("max_conversions_percent", [tr["max_conversions_percent"]])
        lengths = sw.get("test_periods", [t["n_test_periods"]])
        unit_name = "days" if t["granularity"] == "day" else "weeks"
        rows = []
        for share in shares:
            for periods in lengths:
                row = {"max share treated": share, f"test length ({unit_name})": int(periods)}
                if spec_lib.GEOX_PRETEST_MULTIPLIER * periods > t["n_pre_periods"]:
                    row["status"] = f"needs {spec_lib.GEOX_PRETEST_MULTIPLIER * int(periods)} {unit_name} of history"
                    rows.append(row)
                    continue
                try:
                    design = self.geox_design(self.baseline, max_share=share, test_periods=int(periods))
                    cell = design.designs["cell_1"]
                    units = sorted(cell.treatment_geos)
                    row.update({"treated units": len(units), "share treated": self.share_of(self.baseline, units),
                                "minimum detectable lift": cell.minimum_detectable_effect, "status": "ok"})
                except DesignRefused:
                    row["status"] = "no acceptable design (pre-period fit too low)"
                except ValueError as err:
                    row["status"] = str(err)[:90]
                rows.append(row)
                self.say(f"design sweep: share {share:.0%}, {int(periods)} {unit_name} -> {row.get('status')}")
        self.sweep_df = pd.DataFrame(rows)
        if "treated units" in self.sweep_df:
            self.sweep_df["treated units"] = self.sweep_df["treated units"].astype("Int64")
        return self.sweep_df

    # -- orchestration ------------------------------------------------------------------------
    def run_all(self, worlds: Optional[int] = None, sweep: bool = True) -> "Experiment":
        self.load_inputs()
        self.simulate_baseline()
        if self.use_geox:
            self.design_test()
        else:
            self.group = self.analysis_group(self.baseline)
        self.inject()
        if self.use_geox:
            self.measure_all()
            self.score()
            n = self.spec["analysis"]["worlds"] if worlds is None else worlds
            if n:
                self.run_worlds(n)
            if sweep and self.spec["analysis"]["design_sweep"]:
                self.run_design_sweep()
        self.note_truths()
        return self

    def note_truths(self) -> None:
        gt = self.world.ground_truth()
        if abs(gt["realized_lift"] - gt["total_lift"]) > 0.01 and self.spec["contamination"]["share"] == 0 \
                and self.spec["lift"]["lift"] != 0:
            self.warn(f"Conversions are random counts: the lift that landed in this dataset "
                      f"({pct(gt['realized_lift'])}) differs from the configured {pct(gt['total_lift'])}. "
                      "Estimates are scored against what landed.")
        if self.spec["contamination"]["share"] > 0 and self.spec["lift"]["lift"] != 0:
            self.warn(f"With {self.spec['contamination']['share']:.0%} contamination the total effect "
                      f"({pct(gt['total_lift'])}) is not what a control-based method can recover: only "
                      f"{pct(gt['realized_lift'])} landed in the treated units and about "
                      f"{pct(gt['identifiable_lift'])} is identifiable.")
            leaving = self.spec["contamination"]["share"] * gt["expected_incremental_conversions"]
            if leaving > 0 and gt["spillover_to_controls"] < 0.5 * leaving:
                self.warn(f"Only {gt['spillover_to_controls'] / leaving:.0%} of the leaked effect reached control units: "
                          "the rest landed in neighbours that are themselves treated. Contamination matters when "
                          "treated units border controls; at the zip grain with whole states treated most neighbours "
                          "are in the same state, so use the cluster or state grain for contamination studies.")

    # -- reporting ----------------------------------------------------------------------------
    def versions(self) -> dict[str, str]:
        """Package versions that determine the numbers (GeoX's design search changed between releases)."""
        import platform

        import geo_simulator

        out = {"geo_simulator": geo_simulator.__version__, "python": platform.python_version()}
        if self.use_geox:
            out["meridian_geox"] = getattr(_geox(), "__version__", "unknown")
        return out

    def report(self) -> list[str]:
        s, w = self.spec, self.world
        gt = w.ground_truth()
        lines = ["=" * 78, f"GEO EXPERIMENT  {s['name']}  (seed {s['seed']})", "=" * 78]
        lines += spec_lib.describe(s, geox=self.use_geox)[1:]
        lines.append("")
        lines.append(f"TREATED  {len(self.group)} {self.unit} unit(s) = {self.share_of(self.baseline, self.group):.1%} of "
                     f"pre-period conversions" + (f" | GeoX minimum detectable lift "
                                                  f"{self.design.designs['cell_1'].minimum_detectable_effect:.2%}"
                                                  if self.design is not None else ""))
        lines.append("         " + "; ".join(self.group[:10]) + (f"; ... (+{len(self.group) - 10} more)" if len(self.group) > 10 else ""))
        lines.append(f"TRUTH    configured {pct(gt['configured_lift'])} | landed in treated units {pct(gt['realized_lift'])} "
                     f"| {gt['incremental_conversions']:+,.0f} incremental conversions")
        if s["contamination"]["share"] > 0:
            lines.append(f"         leaked into controls: {gt['spillover_to_controls']:+,.0f} conversions "
                         f"({pct(gt['control_contamination'])} of controls) | identifiable lift {pct(gt['identifiable_lift'])}")
        if self.scorecard is not None:
            lines += ["", "SCORECARD (GeoX against the truth)"]
            for window, row in self.scorecard.iterrows():
                lines.append(f"  {window:<18} GeoX {pct(row['GeoX estimate'])} "
                             f"[{pct(row['interval low'])}, {pct(row['interval high'])}]  vs landed "
                             f"{pct(row['landed in treated units'])} (total {pct(row['true total effect'])})")
                lines.append(f"  {'':<18} -> {row['verdict']}")
        if self.worlds_df is not None and len(self.worlds_df):
            lines += ["", f"MANY WORLDS ({self.worlds_df['world'].nunique()} worlds, each designed and analysed afresh)"]
            lines += ["  " + ln for ln in self.worlds_summary().round(2).to_string().splitlines()]
        if self.sweep_df is not None:
            lines += ["", "DESIGN SWEEP (GeoX minimum detectable lift)"]
            lines += ["  " + ln for ln in self.sweep_df.round(4).to_string(index=False, na_rep="-").splitlines()]
        if self.warnings:
            lines += ["", "WARNINGS (pass these on to the user)"] + [f"  - {x}" for x in self.warnings]
        lines += ["", "VERSIONS  " + ", ".join(f"{k} {v}" for k, v in self.versions().items())
                  + "  (the same spec and seed reproduce these numbers only with the same versions)"]
        return lines

    # -- files ---------------------------------------------------------------------------------
    def save(self, outdir: str) -> dict[str, str]:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        name, w = self.spec["name"], self.world
        paths = {
            "panel": out / f"{name}_panel.csv",
            "analyst_brief": out / f"{name}_analyst_brief.json",
            "geography": out / f"{name}_geography.csv",
            "answer_key_csv": out / f"{name}_ANSWER_KEY.csv",
            "answer_key_json": out / f"{name}_ANSWER_KEY.json",
            "lift_profile": out / f"{name}_ANSWER_KEY_lift_profile.csv",
            "spec": out / f"{name}_spec.resolved.json",
        }
        w.to_csv(str(paths["panel"]), minimal=True)
        w.to_csv(str(paths["answer_key_csv"]))
        w.geography.to_csv(paths["geography"], index=False)
        if w.membership is not None:
            paths["membership"] = out / f"{name}_membership.csv"
            w.membership.to_csv(paths["membership"], index=False)
        gt = w.ground_truth()
        profile = gt.pop("lift_profile")
        profile.to_csv(paths["lift_profile"], index=False)
        t = self.spec["time"]
        brief = {"unit_column": w.geo_column, "granularity": t["granularity"], "history_ends": w.periods[t["n_pre_periods"] - 1],
                 "test_start": w.periods[t["n_pre_periods"]], "test_end": w.periods[t["n_pre_periods"] + t["n_test_periods"] - 1],
                 "cooldown_start": w.periods[t["n_pre_periods"] + t["n_test_periods"]] if t["n_cooldown_periods"] else None,
                 "cooldown_end": w.periods[-1] if t["n_cooldown_periods"] else None,
                 "treated_units": self.group, "analysis_unit": self.unit,
                 "note": "Treated and control units, dates and the panel only; the true effect is in the ANSWER_KEY files."}
        paths["analyst_brief"].write_text(json.dumps(brief, indent=2, default=_jsonable))
        key = {"truth": gt, "treated_units": self.group,
               "treated_share_of_conversions": self.share_of(self.baseline, self.group),
               "design": None if self.design is None else {
                   "minimum_detectable_lift": self.design.designs["cell_1"].minimum_detectable_effect,
                   "chosen_by_geox": self.spec["treatment"]["mode"] == "design", "relaxed_r2": self.design_relaxed},
               "scorecard": None if self.scorecard is None else self.scorecard.reset_index().to_dict(orient="records"),
               "worlds": None if self.worlds_df is None else self.worlds_summary().reset_index().to_dict(orient="records"),
               "design_sweep": None if self.sweep_df is None else self.sweep_df.to_dict(orient="records"),
               "calibration": None if w.calibration is None else w.calibration.report.reset_index().to_dict(orient="records"),
               "versions": self.versions(), "warnings": self.warnings}
        paths["answer_key_json"].write_text(json.dumps(key, indent=2, default=_jsonable))
        paths["spec"].write_text(json.dumps(self.spec, indent=2, default=_jsonable))
        if self.design is not None:
            paths["design"] = out / f"{name}_design.json"
            paths["design"].write_text(self.design.export_to_json())
        if self.worlds_df is not None:
            paths["worlds"] = out / f"{name}_worlds.csv"
            self.worlds_df.to_csv(paths["worlds"], index=False)
        if self.sweep_df is not None:
            paths["design_sweep"] = out / f"{name}_design_sweep.csv"
            self.sweep_df.to_csv(paths["design_sweep"], index=False)
        return {k: str(v) for k, v in paths.items()}


def _geolift_sample() -> pd.DataFrame:
    """GeoLift's sample pre-test panel (40 US cities x 90 days), cached after the first download."""
    import urllib.request

    import pyreadr

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / "GeoLift_PreTest.rda"
    if not target.exists():
        errors = []
        for url in spec_lib.GEOLIFT_SAMPLE_URLS:
            try:
                urllib.request.urlretrieve(url, target)
                break
            except Exception as err:  # noqa: BLE001 - try the next mirror
                target.unlink(missing_ok=True)
                errors.append(f"{url}: {err}")
        else:
            raise spec_lib.SpecError(
                "Could not download GeoLift's sample data from any known location:\n  " + "\n  ".join(errors)
                + "\nSave GeoLift_PreTest as a csv (columns date, location, Y) and use "
                  "history: {\"file\": ..., \"date_col\": \"date\", \"geo_col\": \"location\", \"value_col\": \"Y\"}.")
    return next(iter(pyreadr.read_r(str(target)).values()))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--worlds", type=int, default=None, help="override analysis.worlds")
    ap.add_argument("--skip-geox", "--no-geox", dest="skip_geox", action="store_true",
                    help="simulate and inject only (no design, no analysis)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    log = (lambda *_: None) if args.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    try:
        spec = spec_lib.load_spec(args.spec, geox=not args.skip_geox)
        exp = Experiment(spec, use_geox=not args.skip_geox, log=log)
        exp.run_all(worlds=args.worlds)
    except spec_lib.SpecError as err:
        print(f"SPEC ERROR: {err}", file=sys.stderr)
        return 2
    except DesignRefused as err:
        print(f"GEOX REFUSED TO DESIGN THIS TEST: {err}", file=sys.stderr)
        return 3
    paths = exp.save(args.outdir)
    print("\n".join(exp.report()))
    print("\nFILES")
    for key, path in paths.items():
        flag = "   <- instructor only: contains the truth" if ("ANSWER_KEY" in path or "spec.resolved" in path or "_worlds" in path or "_design_sweep" in path) else ""
        print(f"  {key:<16} {path}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

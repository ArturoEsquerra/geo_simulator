"""Shared spec handling for the geo-experiment-simulator skill.

A *spec* is a small JSON file describing the geo experiment a user asked for in
plain language. Everything else in this skill is a deterministic function of the
spec, so the agent's only creative job is natural language -> spec.

This module imports neither geo_simulator nor Meridian GeoX (only the standard
library), so validation is instant and works before any environment exists.
"""

from __future__ import annotations

import copy
import csv
import datetime
import difflib
import json
import re
from pathlib import Path
from typing import Any, Optional


class SpecError(ValueError):
    """A spec that cannot be run. The message is shown to the user."""


# ---------------------------------------------------------------------------
# Allowed keys (kept in step with geo_simulator's config dataclasses; the
# regression suite checks this against the installed package).
# ---------------------------------------------------------------------------

TOP_KEYS = {
    "name", "business", "seed", "country", "geography", "time", "daily_conversions",
    "baseline", "noise", "history", "lift", "treatment", "contamination", "analysis",
}
GEOGRAPHY_KEYS = {
    "grain", "n_clusters", "n_cities", "mapping", "units_file", "state_population",
    "postal_file", "city_min_distance_km", "min_state_share", "cluster_seed",
}
MAPPING_KEYS = {"file", "format"}
TIME_KEYS = {"granularity", "start_date", "n_pre_periods", "n_test_periods", "n_cooldown_periods"}
BASELINE_KEYS = {
    "annual_growth", "market_volatility", "n_factors", "factor_volatility", "loading_sd",
    "weekly_pattern", "yearly_amplitude", "seasonality_loading_sd", "idio_sd", "idio_ar",
    "geo_trend_sd", "propensity_sd", "shocks", "state_shock_sd", "state_shock_ar",
}
NOISE_KEYS = {"distribution", "overdispersion", "nb_concentration"}
HISTORY_KEYS = {"source", "file", "date_col", "geo_col", "value_col", "min_mean"}
LIFT_KEYS = {"lift", "shape", "ramp_periods", "cooldown", "cooldown_decay", "geo_heterogeneity"}
TREATMENT_KEYS = {"mode", "geos", "n_geos", "level", "max_conversions_percent", "exclude_extremes"}
CONTAMINATION_KEYS = {"share", "n_neighbors", "bandwidth_km", "max_distance_km"}
ANALYSIS_KEYS = {"alpha", "min_r2", "worlds", "design_sweep"}
SWEEP_KEYS = {"max_conversions_percent", "test_periods"}

GRAINS = ("zip", "cluster", "state", "city")
GRANULARITIES = ("day", "week")
SHAPES = ("constant", "increasing")
COOLDOWNS = ("none", "decay")
DISTRIBUTIONS = ("negative_binomial", "poisson", "none")
TREATMENT_MODES = ("design", "random", "explicit")
TREATMENT_LEVELS = ("geo", "state")
MAPPING_FORMATS = ("gma", "generic")

# Rules of Meridian GeoX (v1.0): at least this many test periods, and a
# pre-period at least this many times as long as the test.
# Country names the validator can map to an ISO code without GeoNames (used only to sanity-check a GMA file).
COMMON_COUNTRIES = {
    "united states": "US", "usa": "US", "us": "US", "mexico": "MX", "canada": "CA", "argentina": "AR",
    "colombia": "CO", "peru": "PE", "chile": "CL", "brazil": "BR", "germany": "DE", "spain": "ES", "france": "FR",
    "united kingdom": "GB", "uk": "GB", "great britain": "GB", "italy": "IT", "india": "IN", "australia": "AU",
}

GEOX_MIN_TEST_PERIODS = 2
GEOX_PRETEST_MULTIPLIER = 3

# The sample panel that ships with GeoLift (40 US cities x 90 days). GeoLift continues as the `causewise`
# package, so that repository is tried first; Meta's old repository (now GeoLift-Legacy) and the geolift
# mirror follow as fallbacks. All three serve byte-identical data (checked by SHA-256).
GEOLIFT_SAMPLE_URLS = (
    "https://raw.githubusercontent.com/causewise/causewise/main/data/GeoLift_PreTest.rda",
    "https://raw.githubusercontent.com/facebookincubator/GeoLift-Legacy/main/data/GeoLift_PreTest.rda",
    "https://raw.githubusercontent.com/geolift/GeoLift/main/data/GeoLift_PreTest.rda",
)
GEOLIFT_SAMPLE_COLUMNS = {"date_col": "date", "geo_col": "location", "value_col": "Y"}

DEFAULTS = {
    "name": "geo_experiment",
    "seed": 2026,
    "grain": "cluster",
    "n_clusters": 80,
    "n_cities": 40,
    "granularity": "day",
    "start_date": "2024-01-01",
    "n_pre_periods": 90,
    "n_test_periods": 28,
    "n_cooldown_periods": 0,
    "daily_conversions": 20_000,
    "max_conversions_percent": 0.15,
    "n_geos": 3,
    "alpha": 0.1,
    "min_r2": 0.8,
    "worlds": 0,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def slug(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return out[:60] or DEFAULTS["name"]


def _suggest(word: str, options) -> str:
    near = difflib.get_close_matches(str(word), sorted(options), n=1)
    return f" Did you mean '{near[0]}'?" if near else ""


def _check_keys(block: dict, allowed: set, where: str) -> None:
    if not isinstance(block, dict):
        raise SpecError(f"'{where}' must be a JSON object, got {type(block).__name__}.")
    for key in block:
        if key not in allowed:
            raise SpecError(f"Unknown field '{key}' in {where}.{_suggest(key, allowed)} "
                            f"Valid fields: {', '.join(sorted(allowed))}.")


def _num(value: Any, where: str, lo: Optional[float] = None, hi: Optional[float] = None,
         lo_open: bool = False, hi_open: bool = False, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{where} must be a number, got {value!r}.")
    if integer and int(value) != value:
        raise SpecError(f"{where} must be a whole number, got {value!r}.")
    if lo is not None and (value <= lo if lo_open else value < lo):
        raise SpecError(f"{where} must be {'>' if lo_open else '>='} {lo}, got {value}.")
    if hi is not None and (value >= hi if hi_open else value > hi):
        raise SpecError(f"{where} must be {'<' if hi_open else '<='} {hi}, got {value}.")
    return int(value) if integer else float(value)


def _choice(value: Any, options: tuple, where: str) -> str:
    if value not in options:
        raise SpecError(f"{where} must be one of {list(options)}, got {value!r}.{_suggest(value, options)}")
    return value


def _date(value: Any, where: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(str(value))
    except ValueError:
        raise SpecError(f"{where} must be a date like 2024-01-01, got {value!r}.")


def _file(path: Any, where: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise SpecError(f"{where} must be a file path.")
    p = Path(path).expanduser()
    if not p.is_file():
        raise SpecError(f"{where}: no such file: {path}. Give the full path, or upload the file first.")
    return str(p.resolve())


def _csv_header(path: str) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle), [])


def _csv_values(path: str, column: str) -> set[str]:
    """Distinct values of one column (case-insensitive header), read with the csv module (no pandas)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = [h.strip().lower() for h in next(reader, [])]
        idx = header.index(column.lower())
        return {row[idx].strip() for row in reader if len(row) > idx}


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalize(raw: dict, geox: bool = True) -> dict:
    """Validate ``raw`` and return a copy with skill-level defaults filled in.

    Blocks that map straight onto geo_simulator configs (``baseline``,
    ``noise``, ``lift``...) keep only the values the user set: the package's
    own defaults apply to the rest, so they cannot drift out of step with this
    file. Private keys (``_...``) hold derived facts.

    Args:
        raw: The spec as written.
        geox: Whether Meridian GeoX will be used (design / analysis). GeoX
            imposes extra rules on test and pre-period length.

    Raises:
        SpecError: with one actionable message.
    """
    if not isinstance(raw, dict):
        raise SpecError("The spec must be a JSON object.")
    spec = copy.deepcopy(raw)
    warnings: list[str] = []
    _check_keys(spec, TOP_KEYS, "the spec")

    spec["name"] = slug(spec.get("name", DEFAULTS["name"]))
    spec["business"] = str(spec.get("business", ""))
    spec["seed"] = int(_num(spec.get("seed", DEFAULTS["seed"]), "seed", integer=True))

    country = spec.get("country")
    if not isinstance(country, str) or not country.strip():
        raise SpecError("'country' is required: an ISO code (US, MX, CA, ...) or an English name.")
    spec["country"] = country.strip()

    # --- geography ---------------------------------------------------------
    g = spec.setdefault("geography", {})
    _check_keys(g, GEOGRAPHY_KEYS, "geography")
    g["grain"] = _choice(g.get("grain", DEFAULTS["grain"]), GRAINS, "geography.grain")
    g["n_clusters"] = int(_num(g.get("n_clusters", DEFAULTS["n_clusters"]), "geography.n_clusters", lo=2, integer=True))
    g["n_cities"] = int(_num(g.get("n_cities", DEFAULTS["n_cities"]), "geography.n_cities", lo=2, integer=True))
    if "city_min_distance_km" in g:
        _num(g["city_min_distance_km"], "geography.city_min_distance_km", lo=0)
    if "min_state_share" in g:
        _num(g["min_state_share"], "geography.min_state_share", lo=0, hi=0.5, hi_open=True)
    if "cluster_seed" in g:
        _num(g["cluster_seed"], "geography.cluster_seed", integer=True)
    if "state_population" in g:
        sp = g["state_population"]
        if not isinstance(sp, dict) or not sp:
            raise SpecError("geography.state_population must be an object like {\"Texas\": 29145505}.")
        for state, pop in sp.items():
            _num(pop, f"geography.state_population['{state}']", lo=0, lo_open=True)
    if "postal_file" in g and not isinstance(g["postal_file"], str):
        raise SpecError("geography.postal_file must be text, e.g. \"CA_full\".")

    inputs: list[str] = []
    if "mapping" in g:
        m = g["mapping"]
        _check_keys(m, MAPPING_KEYS, "geography.mapping")
        if "file" not in m:
            raise SpecError("geography.mapping needs a 'file' (the Google GMA csv, or a zip -> unit csv).")
        m["format"] = _choice(m.get("format", "gma"), MAPPING_FORMATS, "geography.mapping.format")
        m["file"] = _file(m["file"], "geography.mapping.file")
        if g["grain"] != "cluster":
            raise SpecError(f"A GMA/DMA mapping defines clusters. Set geography.grain to 'cluster' "
                            f"(it is '{g['grain']}').")
        header = {h.strip().lower() for h in _csv_header(m["file"])}
        need = {"postcode", "countrycode", "gma", "geoname"} if m["format"] == "gma" else {"zip", "geo"}
        if not need <= header:
            raise SpecError(f"{m['file']} must have columns "
                            f"{', '.join({'gma': ['PostCode', 'CountryCode', 'Gma', 'GeoName']}.get(m['format'], ['zip', 'geo']))} "
                            f"(case does not matter); found: {', '.join(_csv_header(m['file'])) or 'none'}.")
        if m["format"] == "gma":
            iso = spec["country"].upper() if len(spec["country"]) == 2 else COMMON_COUNTRIES.get(spec["country"].lower())
            present = {c.upper() for c in _csv_values(m["file"], "countrycode")}
            if iso and iso not in present:
                raise SpecError(f"{Path(m['file']).name} has no rows for country {iso} (CountryCode values found: "
                                f"{', '.join(sorted(present)[:10]) or 'none'}). Use the matching country, or the right file.")
        if "n_clusters" in raw.get("geography", {}):
            warnings.append("geography.n_clusters is ignored because geography.mapping defines the clusters.")
        inputs.append(m["file"])
    if "units_file" in g:
        if "mapping" in g:
            raise SpecError("Use either geography.mapping (group the country's zips) or geography.units_file "
                            "(replace the geography with your own units), not both.")
        g["units_file"] = _file(g["units_file"], "geography.units_file")
        header = {h.strip().lower() for h in _csv_header(g["units_file"])}
        if not {"geo", "state", "population"} <= header:
            raise SpecError("geography.units_file needs columns geo, state, population "
                            "(and latitude, longitude if you want contamination).")
        inputs.append(g["units_file"])

    # --- time --------------------------------------------------------------
    t = spec.setdefault("time", {})
    _check_keys(t, TIME_KEYS, "time")
    t["granularity"] = _choice(t.get("granularity", DEFAULTS["granularity"]), GRANULARITIES, "time.granularity")
    t["start_date"] = _date(t.get("start_date", DEFAULTS["start_date"]), "time.start_date").isoformat()
    for key in ("n_pre_periods", "n_test_periods", "n_cooldown_periods"):
        t[key] = int(_num(t.get(key, DEFAULTS[key]), f"time.{key}", lo=0 if key == "n_cooldown_periods" else 1,
                          integer=True))
    unit_name = "days" if t["granularity"] == "day" else "weeks"
    if t["granularity"] == "week" and _date(t["start_date"], "time.start_date").weekday() != 0:
        warnings.append(f"time.start_date {t['start_date']} is not a Monday: weekly data starts on the Monday "
                        "of that week.")
    if geox:
        if t["n_test_periods"] < GEOX_MIN_TEST_PERIODS:
            raise SpecError(f"Meridian GeoX needs a test of at least {GEOX_MIN_TEST_PERIODS} {unit_name}; "
                            f"time.n_test_periods is {t['n_test_periods']}.")
        need = GEOX_PRETEST_MULTIPLIER * t["n_test_periods"]
        if t["n_pre_periods"] < need:
            raise SpecError(f"Meridian GeoX needs a pre-period at least {GEOX_PRETEST_MULTIPLIER}x as long as the "
                            f"test: a {t['n_test_periods']}-{unit_name[:-1]} test needs time.n_pre_periods >= {need} "
                            f"(it is {t['n_pre_periods']}). Lengthen the history or shorten the test.")
    if t["n_pre_periods"] < (28 if t["granularity"] == "day" else 8):
        warnings.append(f"A pre-period of {t['n_pre_periods']} {unit_name} is very short; estimates will be noisy.")
    spec["daily_conversions"] = _num(spec.get("daily_conversions", DEFAULTS["daily_conversions"]),
                                     "daily_conversions", lo=0, lo_open=True)

    # --- baseline / noise --------------------------------------------------
    b = spec.setdefault("baseline", {})
    _check_keys(b, BASELINE_KEYS, "baseline")
    if "annual_growth" in b:
        _num(b["annual_growth"], "baseline.annual_growth", lo=-0.9, lo_open=True)
    for key in ("market_volatility", "factor_volatility", "loading_sd", "yearly_amplitude",
                "seasonality_loading_sd", "idio_sd", "geo_trend_sd", "propensity_sd", "state_shock_sd"):
        if key in b:
            _num(b[key], f"baseline.{key}", lo=0)
    if "n_factors" in b:
        _num(b["n_factors"], "baseline.n_factors", lo=0, integer=True)
    for key in ("idio_ar", "state_shock_ar"):
        if key in b:
            _num(b[key], f"baseline.{key}", lo=-1, hi=1, lo_open=True, hi_open=True)
    if "weekly_pattern" in b:
        wp = b["weekly_pattern"]
        if not isinstance(wp, list) or len(wp) != 7:
            raise SpecError("baseline.weekly_pattern needs 7 numbers, Monday to Sunday.")
        for i, v in enumerate(wp):
            _num(v, f"baseline.weekly_pattern[{i}]", lo=0, lo_open=True)
    if "shocks" in b:
        if not isinstance(b["shocks"], list):
            raise SpecError("baseline.shocks must be a list of [date, multiplier], e.g. [[\"2024-11-29\", 1.6]].")
        for i, item in enumerate(b["shocks"]):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise SpecError(f"baseline.shocks[{i}] must be [date, multiplier].")
            _date(item[0], f"baseline.shocks[{i}][0]")
            _num(item[1], f"baseline.shocks[{i}][1]", lo=0, lo_open=True)
    n = spec.setdefault("noise", {})
    _check_keys(n, NOISE_KEYS, "noise")
    if "distribution" in n:
        _choice(n["distribution"], DISTRIBUTIONS, "noise.distribution")
    if "overdispersion" in n:
        _num(n["overdispersion"], "noise.overdispersion", lo=0)
    if n.get("nb_concentration") is not None:
        _num(n["nb_concentration"], "noise.nb_concentration", lo=0, lo_open=True)

    # --- history (calibration) --------------------------------------------
    if "history" in spec and spec["history"] is not None:
        h = spec["history"]
        _check_keys(h, HISTORY_KEYS, "history")
        if h.get("source") not in (None, "geolift_sample"):
            raise SpecError("history.source must be 'geolift_sample' (or omit it and give a 'file').")
        if h.get("source") and h.get("file"):
            raise SpecError("history: give either source 'geolift_sample' or a 'file', not both.")
        if h.get("source") == "geolift_sample":
            h.update(GEOLIFT_SAMPLE_COLUMNS)
        elif "file" in h:
            h["file"] = _file(h["file"], "history.file")
            h.setdefault("date_col", "date")
            h.setdefault("geo_col", "geo")
            h.setdefault("value_col", "conversions")
            header = _csv_header(h["file"])
            for key in ("date_col", "geo_col", "value_col"):
                if h[key] not in header:
                    raise SpecError(f"history.{key} '{h[key]}' is not a column of {h['file']} "
                                    f"(columns: {', '.join(header)}).{_suggest(h[key], header)}")
            inputs.append(h["file"])
        else:
            raise SpecError("history needs source 'geolift_sample' or a 'file' with date, geo and conversions columns.")
        if "min_mean" in h:
            _num(h["min_mean"], "history.min_mean", lo=0)
    else:
        spec["history"] = None

    # --- lift --------------------------------------------------------------
    lf = spec.get("lift")
    if not isinstance(lf, dict) or "lift" not in lf:
        raise SpecError("'lift.lift' is required: the true effect, e.g. 0.05 for +5%, 0 for an A/A test, "
                        "-0.03 for a 3% decrease.")
    _check_keys(lf, LIFT_KEYS, "lift")
    lf["lift"] = _num(lf["lift"], "lift.lift", lo=-1, lo_open=True)
    lf["shape"] = _choice(lf.get("shape", "constant"), SHAPES, "lift.shape")
    lf["cooldown"] = _choice(lf.get("cooldown", "none"), COOLDOWNS, "lift.cooldown")
    if "cooldown_decay" in lf:
        _num(lf["cooldown_decay"], "lift.cooldown_decay", lo=0, hi=1, hi_open=True)
    if "geo_heterogeneity" in lf:
        _num(lf["geo_heterogeneity"], "lift.geo_heterogeneity", lo=0)
    if lf.get("ramp_periods") is not None:
        _num(lf["ramp_periods"], "lift.ramp_periods", lo=1, hi=t["n_test_periods"], integer=True)
        if lf["shape"] != "increasing":
            warnings.append("lift.ramp_periods is ignored unless lift.shape is 'increasing'.")
    if lf["cooldown"] == "decay" and t["n_cooldown_periods"] == 0:
        warnings.append("lift.cooldown is 'decay' but time.n_cooldown_periods is 0: there is no cooldown to carry "
                        "the effect into.")
    if lf["cooldown"] == "none" and "cooldown_decay" in lf:
        warnings.append("lift.cooldown_decay is ignored when lift.cooldown is 'none'.")
    if 0 < abs(lf["lift"]) < 0.01:
        warnings.append(f"A lift of {lf['lift']:+.2%} is smaller than the minimum detectable lift of almost any geo test "
                        "(usually 1-3%): expect GeoX to call it inconclusive, which would be the right answer, not a failure.")
    if abs(lf["lift"]) > 0.5:
        warnings.append(f"A lift of {lf['lift']:+.0%} is far outside what advertising typically produces.")

    # --- treatment ---------------------------------------------------------
    tr = spec.setdefault("treatment", {})
    _check_keys(tr, TREATMENT_KEYS, "treatment")
    if "mode" in tr:
        mode = _choice(tr["mode"], TREATMENT_MODES, "treatment.mode")
    elif "geos" in tr:
        mode = "explicit"
    elif "n_geos" in tr:
        mode = "random"
    else:
        mode = "design"
    tr["mode"] = mode
    default_level = "state" if g["grain"] == "zip" else "geo"
    tr["level"] = _choice(tr.get("level", default_level), TREATMENT_LEVELS, "treatment.level")
    tr["max_conversions_percent"] = _num(tr.get("max_conversions_percent", DEFAULTS["max_conversions_percent"]),
                                         "treatment.max_conversions_percent", lo=0, hi=0.5, lo_open=True)
    tr["exclude_extremes"] = bool(tr.get("exclude_extremes", True))
    if mode == "explicit":
        geos = tr.get("geos")
        if not isinstance(geos, list) or not geos or not all(isinstance(x, str) for x in geos):
            raise SpecError("treatment.geos must be a non-empty list of unit names when treatment.mode is 'explicit'.")
    elif "geos" in tr:
        raise SpecError(f"treatment.geos is only used when treatment.mode is 'explicit' (it is '{mode}').")
    if mode == "random":
        tr["n_geos"] = int(_num(tr.get("n_geos", DEFAULTS["n_geos"]), "treatment.n_geos", lo=1, integer=True))
    elif "n_geos" in tr:
        raise SpecError(f"treatment.n_geos is only used when treatment.mode is 'random' (it is '{mode}').")
    if mode == "design" and not geox:
        raise SpecError("treatment.mode 'design' needs Meridian GeoX, which is switched off. Use 'random' or 'explicit'.")
    if mode == "design" and tr["level"] == "state" and g["grain"] != "zip":
        raise SpecError("When GeoX designs the test it chooses individual units, so treatment.level must be 'geo' "
                        "(to treat whole states, name them: treatment.mode 'explicit', level 'state').")
    if g["grain"] == "zip" and tr["level"] == "geo" and geox:
        raise SpecError("Individual zip codes cannot be analysed with GeoX (zip series are mostly zeros). Treat whole "
                        "states (treatment.level 'state'), or use geography.grain 'cluster'.")

    # --- contamination -----------------------------------------------------
    c = spec.setdefault("contamination", {})
    if "buffer" in c:
        raise SpecError("contamination.buffer no longer exists: whenever contamination.share > 0 the run reports GeoX "
                        "both with all controls and with a buffer (the contaminated controls removed). Delete the field.")
    _check_keys(c, CONTAMINATION_KEYS, "contamination")
    c["share"] = _num(c.get("share", 0.0), "contamination.share", lo=0, hi=1)
    if "n_neighbors" in c:
        _num(c["n_neighbors"], "contamination.n_neighbors", lo=1, integer=True)
    if "bandwidth_km" in c:
        _num(c["bandwidth_km"], "contamination.bandwidth_km", lo=0, lo_open=True)
    if c.get("max_distance_km") is not None:
        _num(c["max_distance_km"], "contamination.max_distance_km", lo=0, lo_open=True)
    if c["share"] == 0 and any(k in c for k in ("n_neighbors", "bandwidth_km", "max_distance_km")):
        warnings.append("contamination settings are ignored because contamination.share is 0.")
    if c["share"] > 0 and lf["lift"] == 0:
        warnings.append("contamination.share is set, but a lift of 0 has no effect to leak.")

    # --- analysis ----------------------------------------------------------
    an = spec.setdefault("analysis", {})
    _check_keys(an, ANALYSIS_KEYS, "analysis")
    an["alpha"] = _num(an.get("alpha", DEFAULTS["alpha"]), "analysis.alpha", lo=0, hi=0.5, lo_open=True, hi_open=True)
    an["min_r2"] = _num(an.get("min_r2", DEFAULTS["min_r2"]), "analysis.min_r2", lo=0, hi=1, hi_open=True)
    an["worlds"] = int(_num(an.get("worlds", DEFAULTS["worlds"]), "analysis.worlds", lo=0, integer=True))
    if an["worlds"] and an["worlds"] < 30:
        warnings.append(f"analysis.worlds = {an['worlds']} gives rough rates (each world moves a rate by "
                        f"{100 / an['worlds']:.0f} points); use 100 or more for conclusions.")
    sweep = an.get("design_sweep")
    if sweep:
        _check_keys(sweep, SWEEP_KEYS, "analysis.design_sweep")
        for key in SWEEP_KEYS:
            if key in sweep and (not isinstance(sweep[key], list) or not sweep[key]):
                raise SpecError(f"analysis.design_sweep.{key} must be a non-empty list.")
        for v in sweep.get("max_conversions_percent", []):
            _num(v, "analysis.design_sweep.max_conversions_percent[]", lo=0, hi=0.5, lo_open=True)
        for v in sweep.get("test_periods", []):
            _num(v, "analysis.design_sweep.test_periods[]", lo=GEOX_MIN_TEST_PERIODS, integer=True)
            if GEOX_PRETEST_MULTIPLIER * v > t["n_pre_periods"]:
                warnings.append(f"design_sweep test length {int(v)} {unit_name} needs {GEOX_PRETEST_MULTIPLIER * int(v)} "
                                f"{unit_name} of history (time.n_pre_periods is {t['n_pre_periods']}): it will be skipped.")
        if not geox:
            raise SpecError("analysis.design_sweep needs Meridian GeoX, which is switched off.")
    else:
        an["design_sweep"] = None
    if an["worlds"] and not geox:
        raise SpecError("analysis.worlds needs Meridian GeoX, which is switched off.")

    # --- derived facts -----------------------------------------------------
    unit_col = g["grain"]
    spec["_unit"] = unit_col
    spec["_analysis_unit"] = "state" if g["grain"] == "zip" else unit_col
    spec["_period_days"] = 7 if t["granularity"] == "week" else 1
    spec["_test_days"] = t["n_test_periods"] * spec["_period_days"]
    spec["_geox_granularity"] = "WEEKLY" if t["granularity"] == "week" else "DAILY"
    spec["_n_periods"] = t["n_pre_periods"] + t["n_test_periods"] + t["n_cooldown_periods"]
    spec["_inputs"] = inputs
    spec["_warnings"] = warnings
    return spec


def read_raw(path: str) -> dict:
    """Read a spec file and make its file paths absolute (a relative path is looked up next to the
    spec first, then in the current directory), so the spec works from any folder."""
    try:
        raw = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise SpecError(f"no such file: {path}")
    except json.JSONDecodeError as err:
        raise SpecError(f"{path} is not valid JSON ({err}).")
    if not isinstance(raw, dict):
        raise SpecError(f"{path} must contain a JSON object.")
    here = Path(path).resolve().parent

    def fix(value: Any) -> Any:
        if not isinstance(value, str) or not value.strip():
            return value
        p = Path(value).expanduser()
        if p.is_absolute() or p.exists():
            return value
        return str(here / p) if (here / p).exists() else value

    g, h = raw.get("geography"), raw.get("history")
    if isinstance(g, dict):
        if "units_file" in g:
            g["units_file"] = fix(g["units_file"])
        if isinstance(g.get("mapping"), dict) and "file" in g["mapping"]:
            g["mapping"]["file"] = fix(g["mapping"]["file"])
    if isinstance(h, dict) and "file" in h:
        h["file"] = fix(h["file"])
    return raw


def load_spec(path: str, geox: bool = True) -> dict:
    """Read and normalise a spec file (raises SpecError with a clear message)."""
    return normalize(read_raw(path), geox=geox)


# ---------------------------------------------------------------------------
# Description (used by validate_spec.py and the notebook)
# ---------------------------------------------------------------------------

def describe(spec: dict, geox: bool = True) -> list[str]:
    """Plain-language lines summarising what a spec will do (``geox=False``: simulate-only run)."""
    g, t, lf, tr, c, an = (spec[k] for k in ("geography", "time", "lift", "treatment", "contamination", "analysis"))
    p = "days" if t["granularity"] == "day" else "weeks"
    lines = [f"{spec['name']}  (seed {spec['seed']})"]
    if spec["business"]:
        lines.append(f"  business     {spec['business']}")
    if "mapping" in g:
        units = f"{'Google GMAs' if g['mapping']['format'] == 'gma' else 'your zip -> unit mapping'} ({Path(g['mapping']['file']).name})"
    elif "units_file" in g:
        units = f"your own units ({Path(g['units_file']).name})"
    else:
        units = {"zip": "zip codes with population data", "state": "states",
                 "cluster": f"{g['n_clusters']} DMA-like clusters", "city": f"the {g['n_cities']} largest metro areas"}[g["grain"]]
    lines.append(f"  geography    {spec['country']}, {units}")
    cooldown = f" + {t['n_cooldown_periods']} cooldown" if t["n_cooldown_periods"] else ""
    lines.append(f"  period       {t['n_pre_periods']} {p} history + {t['n_test_periods']} test{cooldown}, "
                 f"from {t['start_date']}, {'daily' if t['granularity'] == 'day' else 'weekly'} data")
    lines.append(f"  volume       {spec['daily_conversions']:,.0f} conversions per day nationally")
    shape = lf["shape"] + (f" (ramp {lf['ramp_periods']} {p})" if lf.get("ramp_periods") and lf["shape"] == "increasing" else "")
    cool = f", cooldown {lf['cooldown']}" + (f" x{lf.get('cooldown_decay', 0.5)}" if lf["cooldown"] == "decay" else "")
    het = f", uneven across units (sd {lf['geo_heterogeneity']})" if lf.get("geo_heterogeneity") else ""
    lines.append(f"  true effect  {lf['lift']:+.1%} over the test, {shape}{cool if t['n_cooldown_periods'] else ''}{het}")
    if tr["mode"] == "design":
        who = f"chosen by Meridian GeoX on the pre-period (at most {tr['max_conversions_percent']:.0%} of conversions)"
    elif tr["mode"] == "random":
        who = f"{tr['n_geos']} {'states' if tr['level'] == 'state' else 'units'} drawn at random"
    else:
        who = ", ".join(tr["geos"][:6]) + (" ..." if len(tr["geos"]) > 6 else "")
    lines.append(f"  treatment    {who}")
    if c["share"] > 0:
        lines.append(f"  contamination {c['share']:.0%} of the effect leaks to the nearest "
                     f"{c.get('n_neighbors', 5)} units (fades over {c.get('bandwidth_km', 50):g} km, "
                     f"limit {'none' if ('max_distance_km' in c and c['max_distance_km'] is None) else str(c.get('max_distance_km', 500)) + ' km'}); "
                     "analysed with and without a buffer")
    if spec["history"]:
        h = spec["history"]
        lines.append(f"  baseline     calibrated from {'GeoLift sample data' if h.get('source') else Path(h['file']).name}")
    if spec["baseline"] or spec["noise"]:
        touched = ", ".join(sorted({*spec["baseline"], *spec["noise"]}))
        lines.append(f"  difficulty   custom settings: {touched}")
    extra = []
    if an["worlds"]:
        extra.append(f"{an['worlds']} Monte Carlo worlds")
    if an["design_sweep"]:
        extra.append("design sweep")
    if geox:
        lines.append(f"  inference    Meridian GeoX, {1 - an['alpha']:.0%} intervals, "
                     f"analysed per {spec['_analysis_unit']}" + (f"; {', '.join(extra)}" if extra else ""))
    else:
        lines.append("  inference    none (simulate only: no GeoX design or analysis)")
    return lines

#!/usr/bin/env python3
"""Build a self-contained Colab notebook that reproduces a geo experiment.

    python3 -P scripts/make_notebook.py SPEC.json --out Experiment.ipynb [--worlds N]

The notebook carries the spec, any input files (GMA mapping, history, units;
compressed) and the engine itself: ``spec_lib.py`` and ``run_experiment.py`` are
inlined verbatim at generation time, so the notebook runs the same code that
produced the CSVs and no second implementation can drift.

It installs geo_simulator (from GitHub) and meridian-geox, then walks through
the world, the GeoX design, the injected effect, GeoX's measurement against the
truth, and whatever else the spec asks for (contamination, cooldown, many
worlds, a design sweep).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiment  # noqa: E402  (for encode_file only; heavy imports are lazy)
import spec_lib  # noqa: E402

PACKAGE_SOURCE = "git+https://github.com/ArturoEsquerra/geo_simulator.git"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def portable_spec(raw: dict) -> tuple[dict, dict[str, str]]:
    """Replace file paths by bare file names and return (spec, {name: gz+b64 or ''})."""
    spec = json.loads(json.dumps(raw))
    files: dict[str, str] = {}

    def take(path: str) -> str:
        p = Path(path).expanduser()
        encoded = run_experiment.encode_file(str(p)) if p.is_file() else None
        files[p.name] = encoded or ""
        return p.name

    g = spec.get("geography", {})
    if "mapping" in g and "file" in g["mapping"]:
        g["mapping"]["file"] = take(g["mapping"]["file"])
    if "units_file" in g:
        g["units_file"] = take(g["units_file"])
    if spec.get("history") and spec["history"].get("file"):
        spec["history"]["file"] = take(spec["history"]["file"])
    return spec, files


def build(raw: dict, worlds: int | None) -> dict:
    spec_lib_src = (HERE / "spec_lib.py").read_text()
    engine_src = (HERE / "run_experiment.py").read_text()
    spec, files = portable_spec(raw)
    resolved = spec_lib.normalize(raw)          # validates, and tells us what sections to include
    name, lf, c, an = resolved["name"], resolved["lift"], resolved["contamination"], resolved["analysis"]
    t = resolved["time"]
    n_worlds = an["worlds"] if worlds is None else worlds
    has_contam = c["share"] > 0 and lf["lift"] != 0
    has_cooldown = t["n_cooldown_periods"] >= 2
    has_sweep = bool(an["design_sweep"])
    has_history = bool(resolved["history"])
    has_mapping = "mapping" in resolved["geography"]
    cells: list[dict] = []

    # ---------------------------------------------------------------- title
    title = resolved["business"] or name.replace("_", " ")
    table_rows = []
    for line in spec_lib.describe(resolved)[1:]:
        key, _, value = line.strip().partition("  ")
        table_rows.append(f"| {key.strip()} | {value.strip()} |")
    table = "\n".join(table_rows)
    cells.append(md(f"""
# Geo experiment: {title}

This notebook **reproduces a simulated geo experiment with a known answer** and checks what Meridian GeoX
concludes against the truth. Everything below is generated from one specification, so re-running it gives the same
data (with the same package versions).

| | |
|---|---|
{table}

**How to run:** Runtime > Run all (about 5 minutes; the first cell installs the packages).
**Reading it:** the *true* effect is known because the simulator injected it. GeoX only sees the panel (date, unit, state,
conversions), exactly as an analyst would.

> The answer-key files this notebook writes contain the truth. Keep them away from anyone who is meant to analyse the
> data blind.
"""))

    # ---------------------------------------------------------------- setup
    cells.append(md("## 0. Setup"))
    cells.append(code(f'''
import importlib.util, os, subprocess, sys
IN_COLAB = "google.colab" in sys.modules
PACKAGE_SOURCE = "{PACKAGE_SOURCE}"  # @param {{type:"string"}}

def pip(*args):
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

for module, package in [("geo_simulator", PACKAGE_SOURCE), ("meridian_geox", "meridian-geox"), ("pyreadr", "pyreadr")]:
  if importlib.util.find_spec(module) is None:
    pip(package)

import geo_simulator
have = tuple(int(x) for x in geo_simulator.__version__.split(".")[:3])
assert have >= (0, 2, 2), (f"geo_simulator {{geo_simulator.__version__}} is too old (need >= 0.2.2). "
                           "Run: pip install -U --force-reinstall " + PACKAGE_SOURCE + "   then restart the runtime.")
import meridian_geox
print("geo_simulator", geo_simulator.__version__, "| meridian-geox", meridian_geox.__version__)
'''))

    # ---------------------------------------------------------------- engine + inputs
    cells.append(md("""
## 1. The specification and the engine

The next cell writes the specification, any input files you supplied, and the two modules that run the experiment
(`spec_lib.py` checks the specification; `run_experiment.py` simulates, designs the test with GeoX, injects the effect,
measures it and scores it). They are the same files that produced the CSVs.
"""))
    spec_cell = ["import base64, gzip, json, pathlib", ""]
    spec_cell.append("SPEC_JSON = r'''\n" + json.dumps(spec, indent=2) + "\n'''")
    spec_cell.append("")
    spec_cell.append("INPUT_FILES = {  # name -> gzip + base64 ('' = too large to embed: upload it)")
    for fname, blob in files.items():
        spec_cell.append(f"    {fname!r}: {blob!r},")
    spec_cell.append("}")
    spec_cell.append("""
for fname, blob in INPUT_FILES.items():
    if blob:
        pathlib.Path(fname).write_bytes(gzip.decompress(base64.b64decode(blob)))
    elif not pathlib.Path(fname).exists():
        if IN_COLAB:
            from google.colab import files
            print(f"Upload {fname}")
            uploaded = files.upload()
            assert fname in uploaded, f"Please upload a file named {fname}"
        else:
            raise FileNotFoundError(f"Put {fname} next to this notebook.")
""")
    spec_cell.append("SPEC_LIB_SRC = r'''\n" + spec_lib_src.replace("'''", "' ''") + "\n'''")
    spec_cell.append("")
    spec_cell.append("ENGINE_SRC = r'''\n" + engine_src.replace("'''", "' ''") + "\n'''")
    spec_cell.append("""
pathlib.Path("spec_lib.py").write_text(SPEC_LIB_SRC)
pathlib.Path("run_experiment.py").write_text(ENGINE_SRC)
sys.path.insert(0, ".")
import spec_lib, run_experiment

spec = spec_lib.normalize(json.loads(SPEC_JSON))
print("\\n".join(spec_lib.describe(spec)))
for note in spec["_warnings"]:
    print("NOTE:", note)
""")
    cells.append(code("\n".join(spec_cell)))

    # ---------------------------------------------------------------- helpers
    cells.append(code('''
import warnings, logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

NAVY, TEAL, CORAL, PURPLE, GRAY, INK, MUTED = "#1E2761", "#13A89E", "#F96167", "#8A5CC2", "#B9B8B3", "#1F2333", "#5F6476"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRAY, "axes.labelcolor": MUTED,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E5E0",
                     "grid.linewidth": 0.7, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})

def pct(x, digits=2):
  return f"{x:+.{digits}%}"

def unit_map(ax, geography, title, treated=(), receivers=(), size=1 / 30):
  """One dot per unit at its centroid, sized by population (navy = treated, coral = controls that received leaked effect)."""
  g = geography.dropna(subset=["latitude", "longitude"]).copy()
  if g.empty:
    ax.set_visible(False); return
  if len(g) > 400:  # zips: draw the biggest last
    g = g.sort_values("population")
  lon, lat = g["longitude"].to_numpy(), g["latitude"].to_numpy()
  keep = np.ones(len(g), bool)
  if (lat.min() < 20 and lat.max() > 40 and lon.min() < -150) or (lon.min() < -150 and lon.max() > -60):  # US with Alaska/Hawaii
    keep = (lon > -126) & (lon < -66) & (lat > 24) & (lat < 50)
  else:
    lo_x, hi_x = np.percentile(lon, [1, 99]); lo_y, hi_y = np.percentile(lat, [1, 99])
    keep = (lon >= lo_x - 5) & (lon <= hi_x + 5) & (lat >= lo_y - 5) & (lat <= hi_y + 5)
  g = g[keep]
  colors = np.where(g["geo"].isin(set(treated)), NAVY, np.where(g["geo"].isin(set(receivers)), CORAL, TEAL))
  ax.scatter(g["longitude"], g["latitude"], s=np.clip(np.sqrt(g["population"]) * size * 6, 0.5, 220), c=colors, alpha=0.8,
             linewidths=0, zorder=3)
  ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
  ax.set_aspect(1 / np.cos(np.radians(g["latitude"].median())))
  for side in ax.spines.values():
    side.set_visible(False)

def lift_chart(world, ax):
  """True effect per period (line) against what actually landed in the treated units (bars)."""
  p = world.lift_profile()
  p = p[p["period"] != "pre"].copy()
  ax.bar(p["date"], 100 * p["realized_lift"], color=GRAY, width=0.8, label="landed in treated units (random counts)")
  ax.plot(p["date"], 100 * p["expected_lift"], color=NAVY, linewidth=2.2, label="true effect created")
  if (p["expected_treated_lift"] - p["expected_lift"]).abs().max() > 1e-6:
    ax.plot(p["date"], 100 * p["expected_treated_lift"], color=CORAL, linewidth=2, linestyle="--",
            label="part that stays in treated units")
  ax.axhline(0, color=INK, linewidth=0.8)
  ax.set(title="The injected effect, per period", ylabel="Lift (%)")
  ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1); ax.tick_params(axis="x", labelrotation=30)

def interval_chart(card, ax):
  """GeoX's estimate and interval for each window, with the truth drawn on top."""
  rows = list(card.iterrows())
  for k, (window, r) in enumerate(rows[::-1]):
    ax.plot([100 * r["interval low"], 100 * r["interval high"]], [k, k], color=CORAL, linewidth=4, solid_capstyle="round",
            label="GeoX interval" if k == 0 else None)
    ax.plot(100 * r["GeoX estimate"], k, "o", color=CORAL, markersize=9, markeredgecolor="white", label="GeoX estimate" if k == 0 else None)
    ax.plot([100 * r["landed in treated units"]] * 2, [k - 0.3, k + 0.3], color=INK, linewidth=3,
            label="landed in treated units" if k == 0 else None)
    if abs(r["true total effect"] - r["landed in treated units"]) > 5e-4:
      ax.plot(100 * r["true total effect"], k, "D", color=INK, markerfacecolor="white", markersize=7,
              label="true total effect" if k == 0 else None)
  ax.set_yticks(range(len(rows)), [w for w, _ in rows[::-1]])
  ax.axvline(0, color=GRAY, linewidth=1)
  ax.set(title="GeoX against the truth", xlabel="Lift (%)")
  ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
'''))

    # ---------------------------------------------------------------- world
    cells.append(md("""
## 2. The world

`geo_simulator` builds the country's units from public GeoNames data (or from your files), simulates the conversions
**with no effect**, and keeps every random draw so that the effect can be added later without changing the world.
"""))
    cells.append(code('''
exp = run_experiment.Experiment(spec, log=print)
exp.load_inputs()
baseline = exp.simulate_baseline()
print()
baseline.summary()
display(baseline.data.head(6))
'''))
    if has_history:
        cells.append(md("""
### Calibration

The baseline's noise, trends and weekly pattern were **estimated from your history** instead of using package defaults.
Settings the history cannot identify keep their defaults and are flagged.
"""))
        cells.append(code('''
cal = baseline.calibration.report.copy()
cal["value"] = cal["value"].astype(str).str.slice(0, 48)
display(cal)
'''))
    if has_mapping:
        cells.append(md("""
### Your units

Every zip is assigned to the unit your file gives it. Zips that the file does not list join the unit of their nearest
listed zip, so no population is lost; `source` says which is which.
"""))
        cells.append(code('''
print(baseline.membership["source"].value_counts().to_string())
display(baseline.geography.nlargest(8, "population")[["geo", "state", "population"]])
'''))
    cells.append(code('''
geo = baseline.geography
fig, ax = plt.subplots(figsize=(9, 5.5))
unit_map(ax, geo, f"{len(geo):,} {baseline.geo_column} units, {geo['population'].sum() / 1e6:,.0f}M people")
plt.tight_layout(); plt.show()
'''))

    # ---------------------------------------------------------------- design
    how = {"design": "Meridian GeoX searches the **pre-period only** for the treatment group whose controls track it best, "
                     "within the cap on the share of conversions treated.",
           "random": "The treatment units are drawn at random with the seed. GeoX is used only for inference.",
           "explicit": "The treatment units are the ones you named. GeoX is used only for inference."}[resolved["treatment"]["mode"]]
    cells.append(md(f"""
## 3. The test design

{how}

The **minimum detectable lift (MDE)** is GeoX's estimate of the smallest true lift it would detect 80% of the time with
this design. Effects well below it will usually come back "inconclusive", which is the correct behaviour.
"""))
    cells.append(code('''
exp.design_test()
cell = exp.design.designs["cell_1"]
share = exp.share_of(exp.baseline, exp.group)
print(f"Treated: {len(exp.group)} {exp.unit} unit(s), {share:.1%} of pre-period conversions")
print(f"GeoX minimum detectable lift: {cell.minimum_detectable_effect:.2%}   |   configured lift: {pct(spec['lift']['lift'])}")
print("Treated units:", "; ".join(exp.group))
for note in exp.warnings:
    print("NOTE:", note)
# Units drawn on the map: for the zip grain GeoX works on states, so every zip of a treated state is treated.
by_state = spec["geography"]["grain"] == "zip"
treated_set = set(geo.loc[geo["state"].isin(exp.group), "geo"]) if by_state else set(exp.group)
fig, ax = plt.subplots(figsize=(9, 5.5))
unit_map(ax, geo, f"Treated units in navy ({share:.0%} of conversions)", treated=treated_set)
plt.tight_layout(); plt.show()
'''))

    # ---------------------------------------------------------------- inject
    cells.append(md(f"""
## 4. Inject the true effect

The simulator now adds the effect to **exactly the treated units**, over the test period
({lf['lift']:+.1%}, {lf['shape']}{', with a decaying carry-over in the cooldown' if lf['cooldown'] == 'decay' and t['n_cooldown_periods'] else ''}).
The world is unchanged: only conversions in the treated units move. Each row of the answer key records its own
counterfactual, so the true incremental conversions are known exactly.

Because conversions are random counts, the lift that **landed** in this dataset differs a little from the configured
one. GeoX is scored against what landed.
"""))
    cells.append(code('''
world = exp.inject()
truth = world.ground_truth()
rows = {"configured lift": truth["configured_lift"], "true total effect": truth["total_lift"],
        "landed in treated units": truth["realized_lift"]}
if spec["contamination"]["share"] > 0:
    rows.update({"landed in control units": truth["control_contamination"], "identifiable by a control-based method": truth["identifiable_lift"]})
display(pd.Series(rows).map(pct).rename("lift").to_frame())
print(f"Incremental conversions that landed in treated units: {truth['incremental_conversions']:+,.0f}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
world.plot(ax=axes[0]); lift_chart(world, axes[1])
plt.tight_layout(); plt.show()
'''))

    # ---------------------------------------------------------------- measure
    cells.append(md(f"""
## 5. What GeoX concludes

GeoX gets only the panel. It fits the treated units on the controls in the pre-period, predicts what the treated units
would have done, and compares. Its {1 - an['alpha']:.0%} interval is adjusted by **placebo tests on the control units**.

{'The cooldown window is measured separately (fitting still uses the pre-period only), so any carry-over after the campaign shows up there.' if has_cooldown else ''}
"""))
    cells.append(code('''
exp.measure_all()
card = exp.score()
display(card.style.format({c: "{:+.2%}" for c in ["true total effect", "landed in treated units", "identifiable", "GeoX estimate",
                                                    "interval low", "interval high"]} | {"true incremental": "{:+,.0f}", "GeoX incremental": "{:+,.0f}",
                                                                                          "error vs landed (pp)": "{:+.2f}"}))
fig, ax = plt.subplots(figsize=(9, 1.6 + 0.9 * len(card)))
interval_chart(card, ax)
plt.tight_layout(); plt.show()
for window, row in card.iterrows():
    print(f"{window}: {row['verdict']}")
for note in exp.warnings:
    print("NOTE:", note)
'''))
    cells.append(code('''
import meridian_geox as geox
geox.plot_analysis(exp.analyses["test"])
'''))

    # ---------------------------------------------------------------- contamination
    if has_contam:
        cells.append(md(f"""
## 6. Contamination

{c['share']:.0%} of each treated unit's effect lands in its nearest units instead (the units that receive it are drawn in
coral). The **total effect is unchanged**; it just lands partly in the controls. That hurts a control-based method twice:
the treated units show less lift, and the contaminated controls make "what would have happened" look too high.

The `buffer` analysis drops every control that received leaked effect and re-designs on what is left. A buffer cleans the
controls but cannot bring back effect that left the treated units, so expect it to move toward *what landed in the
treated units*, not toward the total.
"""))
        cells.append(code('''
recv = exp.receivers(world)
fig, ax = plt.subplots(figsize=(9, 5.5))
receiver_set = set(geo.loc[geo["state"].isin(recv), "geo"]) if by_state else set(recv)
unit_map(ax, geo, f"{len(recv)} control {exp.unit} units received leaked effect (coral)", treated=treated_set, receivers=receiver_set)
plt.tight_layout(); plt.show()
split = pd.Series({"true total effect": truth["total_lift"], "landed in treated units": truth["realized_lift"],
                   "landed in control units": truth["control_contamination"], "identifiable by a control-based method": truth["identifiable_lift"],
                   "conversions that leaked into controls": truth["spillover_to_controls"]})
display(split.to_frame("value").assign(value=lambda d: [pct(v) if abs(v) < 5 else f"{v:+,.0f}" for v in d["value"]]))
'''))

    # ---------------------------------------------------------------- worlds
    cells.append(md(f"""
## {7 if has_contam else 6}. Many worlds: how often is GeoX right?

One dataset is one roll of the dice. Here the whole experiment is repeated in `N_WORLDS` different random worlds (same
units, a fresh history each time, and a **new GeoX design on each world's own pre-period**), once with no effect and once
with the true lift. That gives GeoX's false-alarm rate, its power and how often its interval contains the truth.

Each world takes about 15-20 seconds. Use 100 or more before drawing conclusions; with 10, every rate moves in steps of 10
points.
"""))
    cells.append(code(f'''
N_WORLDS = {n_worlds}  # @param {{type:"integer"}}

if N_WORLDS > 0:
    exp.run_worlds(N_WORLDS)
    display(exp.worlds_summary().style.format({{"average error (pp)": "{{:+.2f}}", "typical error (pp)": "{{:.2f}}",
                                              "interval contains the truth": "{{:.0%}}", "called significant": "{{:.0%}}",
                                              "interval width (pp)": "{{:.2f}}"}}))
    w = exp.worlds_df
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for lift, color in ((0.0, GRAY), (spec["lift"]["lift"], TEAL)):
        sub = w[w["true lift"] == lift]
        ax.scatter(100 * sub["estimate"], np.full(len(sub), f"true {{lift:+.1%}}"), color=color, s=40, alpha=0.8)
        ax.scatter(100 * sub["landed"].mean(), f"true {{lift:+.1%}}", color=INK, marker="|", s=600)
    ax.set(title=f"GeoX estimate in {{w['world'].nunique()}} worlds (bar = what landed, on average)", xlabel="Estimated lift (%)")
    plt.tight_layout(); plt.show()
    print("With no effect, 'called significant' is the false-alarm rate (about", f"{{spec['analysis']['alpha']:.0%}} if GeoX is calibrated).")
else:
    print("Set N_WORLDS above 0 (try 30 to see the shape, 100+ for conclusions) and run this cell again.")
'''))

    # ---------------------------------------------------------------- sweep
    if has_sweep:
        n = 8 if has_contam else 7
        cells.append(md(f"""
## {n}. Design sweep: how long, and how many markets?

GeoX's minimum detectable lift for each combination of **test length** and **cap on the share of conversions treated**,
all on the same simulated history (no test is simulated). A bigger share or a longer test lowers the MDE; the values
are estimates from a stochastic search, so differences of a few tenths of a point between neighbouring cells are noise.
"""))
        cells.append(code('''
sweep = exp.run_design_sweep()
display(sweep.style.format({"share treated": "{:.1%}", "minimum detectable lift": "{:.2%}"}, na_rep="-"))
ok = sweep[sweep["status"] == "ok"]
if len(ok):
    length_col = [c for c in sweep.columns if c.startswith("test length")][0]
    fig, ax = plt.subplots(figsize=(8, 4))
    for share, grp in ok.groupby("max share treated"):
        ax.plot(grp[length_col], 100 * grp["minimum detectable lift"], marker="o", linewidth=2, label=f"up to {share:.0%} treated")
    ax.axhline(100 * abs(spec["lift"]["lift"]), color=INK, linestyle="--", linewidth=1, label="configured lift")
    ax.set(title="Minimum detectable lift by test length", xlabel=length_col, ylabel="MDE (%)"); ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout(); plt.show()
'''))

    # ---------------------------------------------------------------- files
    cells.append(md("""
## Files

The panel an analyst would receive, the answer key, and the GeoX design.
**`*_ANSWER_KEY*` files contain the truth: keep them from anyone modelling blind.**
"""))
    cells.append(code('''
paths = exp.save("outputs")
for key, path in paths.items():
    print(f"{key:<16} {path}" + ("   <- instructor only: contains the truth" if any(t in path for t in ("ANSWER_KEY", "spec.resolved", "_worlds", "_design_sweep")) else ""))
if IN_COLAB:
    import shutil
    from google.colab import files
    shutil.make_archive("geo_experiment_outputs", "zip", "outputs")
    files.download("geo_experiment_outputs.zip")
'''))
    cells.append(md("""
## Limits to keep in mind

1. **The default market is well behaved.** Units share the same market-wide movements, which is what lets controls predict
   treated units. Real markets are messier: calibrate to your history, or turn up the noise and drift dials.
2. **One world proves little.** Judge a design over many worlds (section above), with at least 100.
3. **Contamination is simplified:** same-day, by distance, at a fixed share.
4. **The effect is a multiplier on conversions,** not a media model: no spend, saturation or adstock.
5. **Zip populations are estimated** from GeoNames; its state totals have mixed ages. Supply your own units or official
   figures when it matters.
6. **Changing the test or cooldown length redraws the whole world, history included** (a longer horizon changes the random
   draws). Use the design sweep to compare lengths on one fixed history.
"""))

    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"colab": {"provenance": [], "toc_visible": True},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=None, help="default for the N_WORLDS form field")
    args = ap.parse_args()
    try:
        raw = spec_lib.read_raw(args.spec)
        nb = build(raw, args.worlds)
    except (spec_lib.SpecError, FileNotFoundError) as err:
        print(f"SPEC ERROR: {err}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({len(nb['cells'])} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

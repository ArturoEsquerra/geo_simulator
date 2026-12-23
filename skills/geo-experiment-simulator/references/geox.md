# How Meridian GeoX is used here

GeoX (`meridian-geox`) is the only inference method in this skill. This page is
what you need to explain its output honestly.

## Design

`geox.run_design(pre_period_data, DesignConfig, Constraints)` searches the
**pre-period only** for a treatment group of units whose remaining units
(controls) track it closely, subject to a cap on the share of conversions that
may be treated (`treatment.max_conversions_percent`, default 15%).

Hard rules the validator enforces:

* at least **2 test periods**;
* pre-period of at least **3x the test length** (`pretest_multiplier`);
* weekly data needs `DesignConfig(time_granularity=WEEKLY)` and a test length that
  is a multiple of 7 days (the skill handles both).

A candidate group must reach a pre-period **R-squared >= `analysis.min_r2`**
(default 0.8). If none does, GeoX raises `ValueError("No designs passed the min R2
check ...")`. The engine turns that into **exit code 3, "design refused"**: a real
finding about the market (units too noisy, too few, or drifting apart), not a
crash.

The design reports the **minimum detectable effect (MDE)**: the smallest true
lift GeoX would detect with probability `power` (0.8) at the chosen alpha.

## Modes

| `treatment.mode` | Who picks the treated units | GeoX is used for |
|---|---|---|
| `design` (default) | GeoX, from the pre-period | design **and** analysis |
| `random` | the simulator, by seed | analysis (a template design is built around the group) |
| `explicit` | the user | analysis (same) |

For `random`/`explicit` the group is analysed through a *template design*
(`dataclasses.replace` on a GeoX design). If the group does not pass the R-squared
check the engine retries with `min_r2=0` and **adds a warning**: the result is
still valid, but the fit is poor and the interval will be wide.

## Measurement

For each window (test, and cooldown if there are at least 2 cooldown periods)
`run_geo_analysis` fits the treated units on the controls in the pre-period,
predicts the counterfactual, and reports the **percent lift** with an interval.

Two things worth knowing when you explain it:

* The percent lift is a **log-ratio**, and the interval is **adjusted by placebo
  tests** on the controls (`estimate - quantile(placebo t) * rmse`). If the placebo
  distribution is shifted, the point estimate can sit **outside its own interval**.
  That is legitimate, not a bug; the scorecard flags it ("point inside interval").
* The interval is a `1 - alpha` interval (default 90%).

## Scoring

The scorecard compares GeoX to three truths:

* **true total effect**: what was configured, over all units (contamination
  included);
* **landed in treated units**: what actually appeared in the treated units after
  random counts. **This is what GeoX is judged against.**
* **identifiable**: with contamination, the part a control-based method can see.

A window is "detected" when the interval excludes 0; "correct" when the interval
contains what landed. An effect below the MDE that comes back inconclusive is a
correct outcome.

## Zip grain

GeoX cannot design over thousands of zips. For `grain: "zip"` the engine
aggregates to **states** for design and analysis (`aggregate("state")`) and says
so in the notes. Treatment mode `design` is therefore done at state level.

## Contamination and the buffer

With `contamination.share > 0` (and a non-zero lift) two analyses are reported:
all controls, and a **buffer** analysis that drops every control that received
leaked effect from the pre-period panel before designing and measuring. A buffer
cleans the controls but cannot restore effect that left the treated units, so it
moves toward *what landed in the treated units*, not toward the total effect.

## Versions

GeoX 1.0.1 and 1.1.0 give different designs for the same data (for example an
overdispersion-8 world with seed 4 had no acceptable design on 1.0.1 and an
MDE of 3.15% on 1.1.0). `*_ANSWER_KEY.json` records the versions; quote them when
sharing numbers.

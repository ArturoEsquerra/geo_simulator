# Pitfalls

Things that have bitten real runs, with what to do.

## Reading results

* **One world is one draw.** A configured +5% may land as +4.4% and GeoX may
  estimate +4.3% or +6%. Never judge GeoX or a design from one run. Use
  `analysis.worlds` (>= 100 for rates; each world takes ~15-20 s).
* **Score against "landed in treated units",** not the configured lift (random
  counts move the realised lift, especially for small treated shares).
* **"Inconclusive" below the MDE is correct.** Don't call it a failure.
* **Point estimate outside its interval** can happen: GeoX's interval is
  placebo-adjusted (see [geox.md](geox.md)). The run flags it; pass that on.
* **Cooldown windows are hard.** The carry-over is a fraction of the test lift over
  few periods, so intervals are wide and often include 0.
* **Defaults are a best case.** Units share the same market movements, which is
  why controls predict treated units well. Calibrate to history or turn up
  `baseline.idio_sd` / `noise.overdispersion` before drawing real-world
  conclusions.
* **Contamination at zip grain barely reaches the controls** when the treated
  units are whole states (the leak stays among treated zips). The run says so in
  a note rather than hiding it.

## Inputs

* **History length.** GeoX needs 3x the test length of pre-period. 90 days of
  history supports a test of up to 30 days.
* **Weekly data:** `start_date` should be a Monday for ISO weeks (the validator
  notes otherwise); the test must be at least 2 weeks.
* **GMA files** need columns `PostCode`, `CountryCode`, `Gma`, `GeoName`, and the
  `CountryCode` must match `country`. Zips not listed join their nearest listed
  zip (the run prints how many).
* **GeoX rejects pandas categorical columns.** The engine uses plain strings; if
  you write code against GeoX yourself, convert first.
* **Names must match the geography file.** Unknown treatment names fail with the
  closest suggestions.
* **GeoNames state populations** are mixed vintages; zip-level and state-level
  populations are estimates, not census counts.

## Changing a spec

* **Test or cooldown length redraws the whole world** (history included): a
  longer horizon changes the random draws. To compare lengths on the same history
  use `analysis.design_sweep`.
* `contamination.buffer` no longer exists (the buffer analysis is automatic).
* Raising `analysis.worlds` does not change the single-run results.

## Environment

* **`grep`/`rg` in a Claude Code shell honour `.gitignore`.** To search ignored
  folders (notebooks, whitepaper) use `command grep -rIn`.
* **Folders that shadow the stdlib** (`calendar/`, `select/`, `types/`): always
  `cd "$OUT_DIR"` and run `python3 -P`.
* **Old `geo_simulator`.** Version < 0.2.2 lacks GMA support. The environment script
  checks; in Colab run `pip install -U --force-reinstall git+https://github.com/ArturoEsquerra/geo_simulator.git`
  and restart the runtime.
* **The GeoLift sample moved.** GeoLift continues as the `causewise` package
  (same functions and data, `library(causewise)`); Meta's repository is now
  `GeoLift-Legacy` and the old `facebookincubator/GeoLift` name hosts something
  else. The sample (`data/GeoLift_PreTest.rda`, 3600 rows) is fetched from
  `causewise/causewise` first, with the other two as fallbacks, and cached in
  `~/.cache/geo-experiment-simulator/`. If all fail, pass `history.file`.
* **Version drift.** GeoX 1.0.1 and 1.1.0 behave differently; results in older
  notebooks may not reproduce on current GeoX (see [geox.md](geox.md)).

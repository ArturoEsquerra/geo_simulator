---
name: geo-experiment-simulator
description: >-
  Designs and runs simulated geo experiments with a known true lift using the
  geo_simulator package and Meridian GeoX, and delivers the analyst CSV, an
  answer key and a runnable Colab notebook that scores GeoX against the truth.
  Use when someone asks to design, plan, simulate, power, size or stress-test a
  geo experiment, geo test, matched-market test, lift test, holdout or incrementality
  test; to find the minimum detectable lift (MDE) or how long a test must run or how
  many markets to treat; to generate synthetic geo / DMA / GMA / zip / state / city
  conversion data with a known effect; to check whether GeoX, GeoLift or
  CausalImpact would recover a lift; to see what spillover or contamination, a
  ramp-up, a cooldown or carry-over, or noisy markets do to a geo test; or to
  build a geo-testing exercise or benchmark. Don't use to analyse a real
  experiment's data, to fit or tune a Meridian MMM, or to generate MMM
  (media spend) datasets.
---

# Geo experiment simulator

Turn a plain-language description of a market and a test into a **simulated geo
experiment with a known answer**: the world is simulated with no effect, Meridian
GeoX designs the test on the pre-period only, the true lift is injected into the
designed treatment units, GeoX measures it, and the result is scored against the
truth. You hand back the data, the answer key and a Colab notebook that does the
same thing end to end.

Most people asking for this are **not Python users**. They describe a business
and a test in a sentence. Do the work: don't hand back code to assemble, and
don't make them pick parameters they did not mention.

## How this works

Everything is a deterministic function of one **spec JSON**. Your creative job
is turning the request into that spec; the scripts do the rest, which keeps runs
reproducible and keeps you from hand-writing simulator code.

```
request -> spec.json -> validate_spec.py -> run_experiment.py -> make_notebook.py -> deliverables
```

Run the scripts; do not reimplement them inline. They encode GeoX's rules
(history length, weekly data, refused designs) that are easy to get subtly wrong.

## Workflow

### Step 1 - Choose an output folder and write the spec

* If the user named a folder, use it.
* In a shared or snapshot-backed monorepo checkout, never write outputs into the
  repo: use `$HOME/geo_experiments/<slug>` (or the session's scratch folder).
* Otherwise use `./<slug>` in the user's project folder.

Write `$OUT_DIR/spec.json`. The only **required** fields are `country` and
`lift.lift`; everything else has a default. Read the
[spec reference](resources/spec.reference.md) for every field, and start from the
closest of the [examples](resources/examples/) (they all validate and run).

**Translate the request, don't interrogate.** Map their words with the table below,
make reasonable choices for anything unsaid, and list the assumptions in your
reply. Ask a question only when the answer changes the experiment and you cannot
guess it (see "When to ask").

| They say | Put in the spec |
|---|---|
| "5% lift", "a 5% effect" | `lift.lift: 0.05` |
| "a cut", "turning spend off", "-4%" | negative `lift.lift` |
| "A/A test", "no effect", "does it stay quiet?" | `lift.lift: 0` |
| "ramps up", "takes time to build" | `lift.shape: "increasing"` (+ `ramp_periods`) |
| "effect lingers", "carry-over", "cooldown" | `time.n_cooldown_periods: 14`, `lift.cooldown: "decay"` |
| "some markets respond more" | `lift.geo_heterogeneity: 0.3` |
| "DMAs", "metros", "markets" | `geography.grain: "cluster"` (default, `n_clusters` 80) |
| "Google GMAs" + a file | `geography.mapping: {file, format: "gma"}` |
| "my own market definition" + file | `geography.units_file` (or `mapping` with `format: "generic"`) |
| "states" | `grain: "state"` |
| "cities" | `grain: "city"`, `n_cities` |
| "zip codes" | `grain: "zip"` (GeoX is run per state; says so in the notes) |
| "Mexico / Canada / Chile ..." | `country: "Mexico"` etc. (US, MX, CA, AR, CO, PE, CL built in) |
| "weekly data" | `time.granularity: "week"`, 52+ weeks history |
| "4-week test", "6 weeks" | `time.n_test_periods: 28` (days) or `6` with weekly |
| "leaks into neighbours", "spillover", "people cross the border" | `contamination.share: 0.2` (+ `n_neighbors`, `bandwidth_km`) |
| "use a buffer zone" | nothing to set: with contamination the run reports GeoX both ways |
| "noisy markets", "hard to predict" | `baseline.idio_sd` up, `noise.overdispersion` up (see reference) |
| "like my history", "calibrate to my data" + file | `history: {file, date_col, geo_col, value_col}` |
| "calibrate to a realistic dataset" | `history: {source: "geolift_sample"}` |
| "treat Texas and Florida" | `treatment: {mode: "explicit", level: "state", geos: [...]}` |
| "let GeoX pick the markets" (the default) | `treatment.mode: "design"` |
| "at most 10% of sales in test" | `treatment.max_conversions_percent: 0.10` |
| "how reliable is it?", "how often does it work?" | `analysis.worlds: 100` (about 25 min; say so) |
| "how long / how many markets do I need?" | `analysis.design_sweep` |

Defaults are a **best case** (well-behaved markets with shared movements): say
that when presenting results, and offer the noisier settings.

### Step 2 - Validate

```bash
cd "$OUT_DIR"          # required: see "Working directory"
python3 -P "$SKILL/scripts/validate_spec.py" spec.json
```

It exits 0 and prints a plain-language summary plus NOTES, or exits 2 with
`SPEC ERROR: ...` naming the field and often the fix. Fix the spec and re-run.
Read the NOTES: they flag real problems (a lift too small to detect, too little
history for GeoX, a cooldown that does not exist). Show the user the summary and
any NOTES that change what they should expect.

`$SKILL` is the folder holding this SKILL.md.

### Step 3 - Get an environment

```bash
PY=$(bash "$SKILL/scripts/ensure_env.sh")
```

Prints only the interpreter path (logs go to stderr). It reuses an environment
that already has `geo_simulator` (>= 0.2.2), `meridian-geox` and `pyreadr`, and
otherwise builds `~/.cache/geo-experiment-simulator/venv` (about 2 minutes,
needs internet). Do not `pip install` into the user's own environment.

### Step 4 - Run the experiment

```bash
cd "$OUT_DIR"
"$PY" -P "$SKILL/scripts/run_experiment.py" spec.json --outdir .
```

Takes 15-30 seconds for a single experiment. It prints each stage as it goes and
finishes with a scorecard. Exit codes:

| Exit | Meaning | What to do |
|---|---|---|
| 0 | done | continue |
| 2 | spec error | the message says which field; fix and re-run |
| 3 | **GeoX refused to design a test** (no group of units passed its R-squared check; no files are written) | this is a result, not a crash: report it. Offer fewer/larger units, a calmer market, a longer history or a bigger treated share. |
| 1 | something else | read the traceback; see [pitfalls](references/pitfalls.md) |

With `analysis.worlds` set, add `--worlds N` to override it. Use `--skip-geox`
only for "just the data", which needs `treatment.mode` `random` or `explicit`.

### Step 5 - Build the notebook

```bash
"$PY" -P "$SKILL/scripts/make_notebook.py" spec.json --out "$OUT_DIR/<name>_experiment.ipynb"
```

A self-contained Colab notebook: it carries the spec, any input files and the
engine itself, installs the packages, and narrates the world, the design, the
injected effect, GeoX against the truth, contamination, cooldown, worlds and the
sweep, with charts. Its `N_WORLDS` cell is a form field the user can raise.

### Step 6 - Hand over

Give the user: the notebook, the analyst panel (`<name>_panel.csv`), and the
answer key. Lead with the result in two or three sentences (see "Reporting"),
then the files, then the assumptions you made. Keep file lists short.

**Analyst-safe vs instructor-only.** `*_panel.csv`, `*_analyst_brief.json`,
`*_geography.csv`, `*_membership.csv` and `*_design.json` are safe to give to
someone who will analyse the data blind. Everything with `ANSWER_KEY` in its name
contains the truth, and so do `spec.json`, `*_spec.resolved.json` and the
notebook (they state the true lift). Say which is which, every time.

## Working directory

Always `cd "$OUT_DIR"` first and run Python with `-P` (no implicit script-folder
path). A folder named `calendar/`, `select/`, `types/` or similar in the working
directory shadows the standard library and produces baffling import errors.

## When to ask (and when not to)

Ask only if you cannot sensibly default:

* **No lift given** ("simulate a geo test"): don't ask; use `0.05` and say so.
* **A file the user mentions but did not provide** (GMA mapping, history, units):
  ask for it, or offer the built-in alternative.
* **Which units to treat** when they named places that don't exist at the chosen
  grain (e.g. "treat Austin" with `grain: "state"`): the validator will list the
  closest names; confirm with the user.
* A request that is really about analysing **their real data** or fitting an MMM:
  say this skill does not do that.

## Hard rules

1. **Never hand-write simulation code.** Use the scripts. If something is not
   expressible in the spec, say so rather than improvising.
2. **Score against what landed, not what was configured.** Conversions are random
   counts, so +5% configured may land as +4.4% in this dataset. The scorecard
   shows both; GeoX is judged against "landed in treated units".
3. **One world is one draw.** A single experiment can miss or over-hit through
   luck. Never conclude "GeoX is biased/unreliable/great" from one run; run
   `analysis.worlds` (100+ for rates; with 10 every rate moves in steps of 10
   points). Don't re-seed until the answer looks good.
4. **The design uses the pre-period only.** That is how a real test works and it
   is what the engine does; don't describe it otherwise.
5. **GeoX's rules are real:** at least 2 test periods and a pre-period of at least
   3x the test length. The validator enforces them; don't work around them.
6. **A refusal is an answer.** If GeoX finds no design, report that and why.
7. **Zip grain is analysed per state** (GeoX cannot design over thousands of
   zips); the notes say so.
8. **Report warnings honestly.** If the run says the GeoX point estimate falls
   outside its own interval (legitimate: the interval is placebo-adjusted),
   or that most leak stayed among treated units, pass that on.
9. **Changing the test or cooldown length redraws the whole world, history
   included.** To compare lengths on one fixed history use `analysis.design_sweep`.
10. **Record versions.** `*_ANSWER_KEY.json` stores geo_simulator and GeoX
    versions; GeoX 1.0.1 and 1.1.0 can give different designs for the same data,
    so quote them when sharing numbers.
11. **Never give the answer key to anyone meant to analyse blind.**
12. **Don't publish or push anything** unless the user asks.

## Reporting

After a run, say, in plain words:

* what was simulated (one line: country, units, days, true lift);
* the design: how many units treated, share of conversions, GeoX's **MDE**;
* what GeoX concluded vs what landed, and whether the interval covered it;
* with contamination: the split (total / landed in treated / leaked to controls)
  and what the buffer did;
* with a cooldown: whether carry-over was detected, and how (in)conclusive;
* the caveats that matter here (best-case defaults, one world, anything the NOTES said).

Interpretation guide: an effect **below the MDE** coming back "inconclusive" is
GeoX working correctly. An A/A test being "significant" is a false alarm; one in
ten is expected at alpha 0.1. For a power question, answer from `worlds` / the
sweep, not from the single run.

## Files this produces

| File | Who may see it |
|---|---|
| `<name>_panel.csv` (date, unit, state, conversions) | analyst-safe |
| `<name>_analyst_brief.json` (what was designed, nothing about the truth) | analyst-safe |
| `<name>_geography.csv`, `<name>_membership.csv` | analyst-safe |
| `<name>_design.json` (GeoX design: treated, controls, MDE; pre-period data only) | analyst-safe |
| `spec.json`, `<name>_spec.resolved.json` (state the true lift) | **instructor only** |
| `<name>_ANSWER_KEY.csv`, `_ANSWER_KEY.json`, `_ANSWER_KEY_lift_profile.csv` | **instructor only** |
| `<name>_worlds.csv`, `<name>_design_sweep.csv` (when requested) | instructor only (they score GeoX against truth) |
| `<name>_experiment.ipynb` | contains the spec and the truth: instructor only |

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `SPEC ERROR: ... Did you mean 'grain'?` | typo in a field name: fix it |
| `needs 3 x the test length of history` | raise `time.n_pre_periods` or shorten the test |
| `Unknown treatment geos ... Closest names` | use the exact names from `<name>_geography.csv`, or the suggestion |
| exit 3, "no designs passed the R2 check" | GeoX found no good matched group: report; see pitfalls |
| `404` fetching the GeoLift sample | the script tries three mirrors; if all fail, pass `history.file` |
| notebook cell fails at import | an old `geo_simulator` is installed: `pip install -U --force-reinstall git+https://github.com/ArturoEsquerra/geo_simulator.git`, restart runtime |
| weird `ImportError` for a stdlib module | you are in a folder that shadows it: `cd "$OUT_DIR"`, use `python3 -P` |

More: [pitfalls](references/pitfalls.md), [how GeoX works here](references/geox.md),
[API notes](references/api.md), [validation](VALIDATION.md).

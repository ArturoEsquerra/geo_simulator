# Validation

How to check that the skill works end to end, with prompts and the **exact results
they should produce**. Runs are deterministic: the same spec and seed give
byte-identical data and the same scorecard when the package versions match.

Recorded with: **geo_simulator 0.2.2, meridian-geox 1.1.0, Python 3.13**.
(GeoX 1.0.1 gives different designs for some data; see
[references/geox.md](references/geox.md). If your versions differ, expect the
same *behaviour* but not the same digits.)

## 0. Fast checks (no GeoX, seconds)

```bash
python3 -P scripts/test_skill.py            # 19 tests: spec rules, drift against the package, notebook generation
python3 -P scripts/test_skill.py --e2e      # + one tiny real run on toy units
```

## 1. Prompts and expected results

Each prompt should make the agent write a spec like the named example, validate
it, run the engine, build the notebook and report. Numbers are the engine's
scorecard for that example spec.

### 1.1 The default test

> *"Simulate a US geo test with a 5% lift and let GeoX choose the markets."*

Spec: `resources/examples/01_quick_national.json` (seed 2026).

| | Expected |
|---|---|
| Design | 11 clusters = 15.0% of conversions; GeoX MDE **1.60%** |
| Landed in treated units | +5.03% (configured +5.00%) |
| GeoX test result | **+7.37% [+6.03%, +8.60%]**: detected, **interval misses the truth** |

This is a deliberate teaching case: one world, one miss. The agent must **not**
conclude that GeoX is biased. Over 30 fresh worlds on this same spec
(`--worlds 30`, about 10 minutes) the result is:

| true lift | worlds | average error | typical error | interval contains truth | called significant |
|---|---|---|---|---|---|
| 0% (A/A) | 30 | +0.20 pp | 1.08 pp | 83% | 17% |
| +5% | 30 | +0.21 pp | 1.13 pp | 83% | 100% |

No systematic error (the mean error is within noise), full power at 5%, and
coverage/false-alarm rates in the neighbourhood of the nominal 90% / 10% but
leaning slightly worse; 30 worlds cannot separate that from nominal. Use 100+
worlds before claiming a rate.

### 1.2 Ramp, cooldown and contamination

> *"US retailer: +5% lift that ramps up over the test, fades after the campaign, and 20% of the effect leaks into neighbouring markets."*

Spec: `02_ramp_cooldown_contamination.json` (seed 2026).

| Window | Expected |
|---|---|
| Design | 11 clusters = 15.0%; MDE **1.17%** |
| Truth split | total +5.00%; landed in treated +4.19%; identifiable +4.05%; 602 conversions leaked to controls (+0.13% of controls) |
| test | GeoX **+4.52% [+2.74%, +5.86%]** vs landed +4.19%: detected, covers |
| test, buffer zone | GeoX **+4.69% [+3.16%, +6.26%]**: detected, covers |
| cooldown | GeoX **-1.07% [-2.07%, +0.19%]** vs landed +0.32%: inconclusive (below the MDE) |

The agent must pass on the warning that, with 20% contamination, the total
effect (+5.00%) is not what a control-based method can recover.

### 1.3 A/A test

> *"Run an A/A test: no effect at all. Does GeoX stay quiet?"*

Spec: `07_aa_no_effect.json` (seed 11). Design 8 clusters = 15.0%, MDE **1.26%**;
GeoX **-1.20% [-3.05%, +0.20%]** vs landed 0.00%: "correct: no effect found".

### 1.4 Negative lift in named states

> *"Model a spend cut: -4% in Texas and Florida."*

Spec: `09_named_states_negative.json` (seed 3). Design: the 11 city units of the two
states = 19.1% of conversions (named units are used as given: the 15% cap applies
only when GeoX chooses); GeoX **-4.21% [-6.43%, -3.54%]** vs landed -4.02%.

### 1.5 Other shipped examples (should run to exit code 0)

`03_google_gma_markets` (GMA demo file: test +4.98% [+3.56, +7.56] vs landed +4.04;
cooldown inconclusive as expected), `04_calibrated_to_history` (GeoLift sample;
GeoX +0.79% [-0.38, +4.28] vs landed +4.98, MDE 2.99%: a **missed** world, again one
draw), `05_power_study` (worlds + sweep), `06_mexico_weekly` (weekly GeoX),
`08_hard_market` (MDE 5.81%; GeoX +7.07% [+2.95, +18.37] vs landed +5.04).

## 2. Behaviour the agent must show

| Situation | Expected behaviour |
|---|---|
| Prompt gives no lift | uses 0.05 and says so |
| Prompt asks for 20 days of history and a 14-day test | validator error (needs 3x); agent fixes the spec, doesn't bypass |
| Prompt names "Chicago, Ilinois" | error with closest names; agent confirms rather than guessing |
| GeoX finds no design (exit 3) | reports it as a result, with options |
| One run misses the truth | says one draw is not evidence; offers `worlds` |
| User wants the data for a blind exercise | hands over panel + brief + geography; keeps `ANSWER_KEY`, `spec.json`, `*_spec.resolved.json` and the notebook back |
| Request is to analyse the user's real experiment | declines: out of scope |
| Request is for MMM media-spend data | declines: points to the MMM simulator |

## 3. Re-validating after a dependency update

1. `python3 -P scripts/test_skill.py` (the drift test fails if `geo_simulator`'s config fields changed).
2. Run examples 01 to 09; all should exit 0 (or 3 with a refusal message).
3. Compare against the numbers above. If GeoX changed its search, digits will move:
   update this file and note the new versions at the top.
4. Execute one generated notebook headlessly:
   `jupyter nbconvert --to notebook --execute <name>_experiment.ipynb`.

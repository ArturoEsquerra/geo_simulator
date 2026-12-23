# Script and engine reference

All scripts take the spec path first. Run with the environment's python and `-P`.

| Script | Purpose | Exit codes |
|---|---|---|
| `validate_spec.py SPEC [--show] [--skip-geox]` | check and summarise a spec; `--show` prints the resolved spec | 0 ok, 2 spec error |
| `ensure_env.sh` | print a python that can run everything (building a venv if needed) | 0 ok |
| `run_experiment.py SPEC [--outdir D] [--worlds N] [--skip-geox] [--quiet]` | run the experiment, print the scorecard, write files | 0 ok, 2 spec error, 3 GeoX refused, 1 other |
| `make_notebook.py SPEC --out F.ipynb [--worlds N]` | self-contained Colab notebook | 0 ok, 2 spec error |
| `make_demo_gma.py [--country US] [--markets 120] [--drop 0.03] [--out gma_demo.csv]` | demo Google-GMA-format mapping built from the package's clusters (not real GMAs) | 0 |
| `test_skill.py [--e2e]` | fast regression tests; `--e2e` adds one tiny real run | 0 pass |

Environment variables: `GEO_SIM_VENV` (venv location), `GEO_SIM_PACKAGE` (pip
source for geo_simulator, default the GitHub repo).

## Pipeline (what `run_experiment.py` does)

1. `load_inputs`: read GMA/units/history files; calibrate from history if given.
2. `simulate_baseline`: the **no-effect world** (`lift=0`).
3. `design_test`: GeoX on the pre-period only (or random/explicit group).
4. `inject`: the same world with the lift added to exactly the treated units
   (`with_treatment`); counterfactuals are kept per row.
5. `measure_all`: GeoX on the test window (+ buffer row with contamination,
   + cooldown row when there are at least 2 cooldown periods).
6. `score`: compare with the answer key; `note_truths` adds honest caveats.
7. Optional: `run_worlds(n)` (fresh world and design each time, A/A and lift),
   `run_design_sweep()` (MDE by test length and share treated).
8. `save(outdir)`.

## Using the engine from Python

```python
import sys; sys.path.insert(0, "scripts")
import spec_lib, run_experiment as rx

spec = spec_lib.load_spec("spec.json")
exp = rx.Experiment(spec)
exp.load_inputs(); exp.simulate_baseline(); exp.design_test(); exp.inject(); exp.measure_all()
print(exp.score())                  # scorecard (DataFrame)
exp.run_worlds(30); print(exp.worlds_summary())
```

`Experiment.simulate_world(seed)` gives one more world on the same units;
`exp.versions()` returns the package versions that were used.

## Spec in short

Required: `country`, `lift.lift`. Sections: `geography`, `time`, `baseline`,
`noise`, `history`, `lift`, `treatment`, `contamination`, `analysis`. Full
tables in [spec.reference.md](../resources/spec.reference.md). Unknown fields
are rejected with a suggestion; the allowed baseline/noise/lift/contamination
fields are tested against the installed package so they cannot drift silently.

# geo-experiment-simulator (agent skill)

Ask for a geo experiment in plain language and get back a simulated test with a
**known true lift**: the data an analyst would receive, an answer key, and a Colab
notebook in which Meridian GeoX designs the test on the pre-period, measures the
effect, and is scored against the truth.

> "Simulate a 4-week geo test in Mexico, 5% lift that ramps up, with 20% leaking
> into neighbouring markets. How often would GeoX get it right?"

It builds on [`geo_simulator`](../../README.md) (the simulator) and Meridian GeoX
(design and inference). It is the geo-testing sibling of
[`meridian_simulator`](https://github.com/ArturoEsquerra/meridian_simulator)'s
MMM skill and follows the same layout.

## What it can do

* design a test: GeoX picks the treated markets from the pre-period, within a cap
  on the share of conversions treated; or you name the markets, or draw them at random;
* inject a constant or ramping lift (positive or negative), with a cooldown that
  carries over or decays, and uneven response across units;
* contamination: a share of the effect leaks to nearby control units; GeoX is
  reported with all controls and with a buffer;
* grains: Google GMAs (from your file), DMA-like clusters, states, cities, zips;
  the US, Mexico, Canada, Argentina, Colombia, Peru, Chile, or your own unit file;
* daily or weekly data; baseline noise and difficulty dials; calibration to your
  own history (or the public GeoLift sample);
* power questions: **many worlds** (false-alarm rate, power, coverage) and a
  **design sweep** (minimum detectable lift by test length and share treated).

It does **not** analyse a real experiment's data, fit a Meridian MMM, or generate
MMM spend data.

## Install

Pick one.

**1. Standard skills CLI (`npx skills`: Claude Code, Cursor, Codex, ...)**

```bash
# all projects
npx skills add ArturoEsquerra/geo_simulator --skill geo-experiment-simulator --global
# or this project only
npx skills add ArturoEsquerra/geo_simulator --skill geo-experiment-simulator
```

**2. Antigravity IDE and CLI (`agy`)**

Opening a clone of `geo_simulator` in Antigravity discovers the skill
automatically through `.agents/skills.json`. Or install it in one line:

```bash
agy plugin install https://github.com/ArturoEsquerra/geo_simulator
```

**3. Manual**

```bash
git clone https://github.com/ArturoEsquerra/geo_simulator.git
mkdir -p ~/.claude/skills                       # Claude Code
cp -R geo_simulator/skills/geo-experiment-simulator ~/.claude/skills/
# Antigravity / Gemini CLI: copy into ~/.gemini/config/skills/ instead
```

The first run builds a private Python environment
(`~/.cache/geo-experiment-simulator/venv`, about 2 minutes, internet needed) with
`geo_simulator`, `meridian-geox` and `pyreadr`. Nothing is installed into your own
environment. Set `GEO_SIM_VENV` to put it elsewhere, or `GEO_SIM_PACKAGE` to
install `geo_simulator` from a different source.

## Use it

Just ask. Examples that work:

* "Create a geo experiment: US, 5% lift, 4 weeks, let GeoX choose the markets."
* "I use Google GMAs, here is my mapping file. What is the minimum detectable lift for 6 weeks?"
* "What happens to GeoX if 25% of the effect leaks into neighbouring markets?"
* "Run an A/A test and tell me if GeoX stays quiet."
* "How long should the test be, and how many markets should I treat, to detect 3%?"

## Layout

```
SKILL.md                      workflow and rules the agent follows
README.md                     this file
VALIDATION.md                 prompts with exact expected results (deterministic)
references/                   geox.md  pitfalls.md  api.md
resources/spec.reference.md   every spec field, default and meaning
resources/examples/*.json     nine validated example specs (+ a demo GMA file)
scripts/
  spec_lib.py                 spec checking and defaults (stdlib only)
  validate_spec.py            check a spec, print a summary
  ensure_env.sh               find or build a working Python environment
  run_experiment.py           the engine: simulate, design, inject, measure, score
  make_notebook.py            self-contained Colab notebook (inlines the engine)
  make_demo_gma.py            demo Google-GMA-format file
  test_skill.py               fast regression tests
```

Everything is a function of one spec JSON, so runs are reproducible; the same
spec and seed give identical data and results with the same package versions
(the versions are recorded in the answer key).

## Test it

```bash
python3 -P scripts/test_skill.py          # a few seconds
python3 -P scripts/test_skill.py --e2e    # plus one tiny real run (needs the environment)
```

Then try the prompts in [VALIDATION.md](VALIDATION.md).

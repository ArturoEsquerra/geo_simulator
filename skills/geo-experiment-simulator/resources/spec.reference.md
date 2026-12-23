# Spec reference

A spec is a JSON object. Only `country` and `lift.lift` are required; everything
else defaults sensibly. Run `scripts/validate_spec.py` after writing one: it
returns instantly, needs no environment, and prints one actionable error.

Blocks that map onto `geo_simulator` configs (`baseline`, `noise`, `lift`,
`contamination`, `geography`) contain **only what you want to change**. The
package's own defaults, listed below for reference, apply to the rest.

## Minimal example

```json
{
  "country": "US",
  "lift": {"lift": 0.05}
}
```

That is a complete spec: 80 DMA-like US clusters, 90 days of history, a 28-day
test, 20,000 conversions a day, a constant +5% lift, and a test designed by
Meridian GeoX on the pre-period.

## Top level

| Field | Default | Meaning |
|---|---|---|
| `name` | `"geo_experiment"` | Slugged; prefixes every output file. |
| `business` | `""` | One line for the notebook title. |
| `seed` | `2026` | Same spec + same seed = identical data. Each source of randomness has its own stream, so changing the treatment or the lift never changes the underlying world. |
| `country` | **required** | ISO code (`US`, `MX`, `CA`, `AR`, `CO`, `PE`, `CL`, `DE` ...) or English name. Any country with GeoNames postal codes works. |
| `geography` | see below | The unit of analysis. |
| `time` | see below | Periods. |
| `daily_conversions` | `20000` | National conversions per day, on average, before the test. Weekly data is 7x this per week. |
| `baseline` | `{}` | How the market moves with no test: trend, seasonality, noise, shared structure. |
| `noise` | `{}` | Randomness of the counts themselves. |
| `history` | none | A real or sample history to calibrate the baseline to. |
| `lift` | **required** | The true effect. |
| `treatment` | `{}` | Who is treated. |
| `contamination` | `{}` | Leakage of the effect into neighbouring units. |
| `analysis` | `{}` | Meridian GeoX settings, many-world runs, design sweeps. |

## `geography`

| Field | Default | Meaning |
|---|---|---|
| `grain` | `"cluster"` | The unit that is simulated, treated and analysed. `"zip"`: zip codes with population data (~14,000 in the US; very sparse, analysed per **state**). `"cluster"`: DMA-like groups of zips. `"state"`: first-level divisions. `"city"`: the `n_cities` largest metro areas, one per metro. |
| `n_clusters` | `80` | Clusters for `grain: cluster` (ignored when a `mapping` is given). |
| `n_cities` | `40` | Metros for `grain: city`. |
| `mapping` | none | Your own units. `{"file": "gma.csv", "format": "gma"}` for a Google GMA file (columns `PostCode, CountryCode, Gma, GeoName`), or `"format": "generic"` for any table with columns `zip` and `geo` (Nielsen DMAs, sales territories). Needs `grain: cluster`. |
| `units_file` | none | Replace the geography entirely with your own table: columns `geo, state, population` (add `latitude, longitude` if you want contamination). For stores, territories, countries GeoNames lacks. Not with `mapping`. |
| `state_population` | none | `{"Texas": 29145505}`: rescale a state's zips to official figures. GeoNames' state totals have mixed ages (US Texas and Florida are about a decade old). |
| `postal_file` | none | GeoNames postal file, e.g. `"CA_full"` for full six-character Canadian postcodes (the default is 3-character FSAs). |
| `city_min_distance_km` | `25` | Places closer than this to a larger chosen city are the same metro. |
| `min_state_share` | `0.0001` | Drop territories with a smaller share of the population. |
| `cluster_seed` | `0` | Seeds the clustering only, so clusters stay fixed when `seed` changes. |

**GMA / DMA files.** Leading zeros that spreadsheets strip (`2134` for `02134`)
are restored. Populated zips that the file does not list join the unit of their
nearest listed zip, so no population is lost; the output `_membership.csv` has a
`source` column (`mapping` or `nearest`) saying which. Rows for other countries
are ignored.

## `time`

| Field | Default | Meaning |
|---|---|---|
| `granularity` | `"day"` | `"day"` or `"week"` (weeks start on **Monday**; another start date moves back to its Monday). |
| `start_date` | `"2024-01-01"` | First day of the history. |
| `n_pre_periods` | `90` | History before the test, in days or weeks. |
| `n_test_periods` | `28` | The test. |
| `n_cooldown_periods` | `0` | Time after the campaign stops. |

**Meridian GeoX needs** a test of at least **2 periods** and a history at least
**3x as long as the test** (a 28-day test needs 84 days). The validator
enforces this and says what to change.

## `baseline` (how the market moves)

All units share the market-wide movements (growth, random walk, seasonality,
weekly pattern, shocks), which is what lets control units predict treated units.
Defaults are a well-behaved market.

| Field | Package default | Meaning |
|---|---|---|
| `annual_growth` | `0.03` | Steady national growth per year. |
| `market_volatility` | `0.004` | Daily wander of the national level (a random walk, log scale). |
| `yearly_amplitude` | `0.08` | Size of the yearly season. |
| `seasonality_loading_sd` | `0.1` | How much units differ in seasonal strength. |
| `weekly_pattern` | `[1.00,1.03,1.04,1.03,1.06,0.95,0.89]` | Seven multipliers, Monday to Sunday. |
| `shocks` | `[]` | One-off market-wide events: `[["2024-11-29", 1.6]]` (Black Friday +60%). |
| `idio_sd` | `0.03` | Size of each unit's own short-lived shocks. **The main noise dial.** |
| `idio_ar` | `0.5` | How long those shocks last (near 1 = they barely fade; harder to control for). |
| `state_shock_sd` / `state_shock_ar` | `0.02` / `0.7` | Shocks shared by the units of a state. |
| `n_factors` | `2` | Extra market forces that units respond to differently. |
| `factor_volatility` | `0.003` | Strength of those forces. With `loading_sd` it makes units **drift apart**. |
| `loading_sd` | `0.5` | How differently units respond to them. |
| `geo_trend_sd` | `0` | Each unit gets its own trend. **Breaks the shared structure** that control-based methods rely on. |
| `propensity_sd` | `0` | Conversions per person differ between units (0 = proportional to population). |

### Difficulty dials, in plain language

| User says | Set |
|---|---|
| "noisy", "messy" | `idio_sd` 2-3x default (0.06-0.09) |
| "very noisy counts" | `noise.overdispersion` 2-4 |
| "very clean" | `idio_sd` 0.015, `noise.overdispersion` 0.5 |
| "markets drift apart", "hard for synthetic control" | `n_factors` 3, `factor_volatility` 0.012, `loading_sd` 1.5 |
| "markets don't move together at all" | `geo_trend_sd` 0.3-0.4 (breaks cointegration) |
| "shocks that last", "persistent" | `idio_ar` 0.97 |
| "no randomness", "expected values" | `noise.distribution: "none"` |

Making the data harder can make GeoX **refuse to design a test** (see
`references/pitfalls.md`); that is a result worth reporting, not an error.

## `noise`

| Field | Default | Meaning |
|---|---|---|
| `distribution` | `"negative_binomial"` | `"negative_binomial"`, `"poisson"` (ignores the next two) or `"none"` (expected values, no count noise). |
| `overdispersion` | `1.0` | Extra variance as a multiple of the Poisson variance. Scales with volume, so zips summed to states have the same noise as states simulated directly. |
| `nb_concentration` | none | Optional size-independent noise (a classic negative binomial). Not consistent across grains; leave it out unless asked. |

## `history` (calibrate the baseline to data)

Estimates the baseline and noise settings from a historical panel instead of
using defaults, so the simulated market behaves like yours.

```json
"history": {"source": "geolift_sample"}
"history": {"file": "my_history.csv", "date_col": "date", "geo_col": "market", "value_col": "conversions"}
```

`geolift_sample` is GeoLift's 40-city, 90-day panel (downloaded once). Settings
the history cannot identify (yearly seasonality from 90 days) keep the defaults
and are flagged in the calibration report. Real data is usually **noisier than
the defaults**: GeoLift's sample has about 5x the unit noise. Unit noise is
estimated at the history's grain and transfers best to a similar grain (cities,
clusters, GMAs).

## `lift` (the true effect)

| Field | Default | Meaning |
|---|---|---|
| `lift` | **required** | Lift over the whole test: `0.05` = +5%, `0` = no effect (an A/A test), `-0.04` = -4%. |
| `shape` | `"constant"` | `"constant"`: every day has exactly `lift`. `"increasing"`: the effect ramps up, then stays flat. The plateau is set so the **whole test still averages exactly `lift`**, so the plateau is higher (a 10-day ramp in a 28-day test with `lift` 5% plateaus at 5.97%). |
| `ramp_periods` | one third of the test | Length of the ramp. |
| `cooldown` | `"none"` | After the campaign: `"none"` stops at once; `"decay"` fades geometrically. Needs `n_cooldown_periods`. |
| `cooldown_decay` | `0.5` | Share kept each period: 0.5 fades fast, 0.9 lingers. |
| `geo_heterogeneity` | `0` | Spread of the effect across treated units (0 = identical). The group total is still exactly `lift`. |

## `treatment`

| Field | Default | Meaning |
|---|---|---|
| `mode` | `"design"` (or inferred) | `"design"`: Meridian GeoX picks the units on the pre-period. `"random"`: `n_geos` units drawn with the seed. `"explicit"`: you name them. Inferred from `geos` / `n_geos` if omitted. |
| `geos` | none | Names, for `explicit`. Units are named as in `_geography.csv`; with `level: "state"`, state names. |
| `n_geos` | `3` | How many, for `random`. |
| `level` | `"geo"` (zip grain: `"state"`) | `"geo"`: individual units. `"state"`: every unit of the named states. With `mode: design`, use `"geo"` (zip grain: states). |
| `max_conversions_percent` | `0.15` | Cap on the share of conversions GeoX may treat, `mode: design`. |
| `exclude_extremes` | `true` | `random`: skip the largest and smallest 10% of units (they are hard to match). |

At the **zip grain** GeoX analyses **states** (zips are mostly zeros), so
treatment is whole states; treating individual zips cannot be analysed.

## `contamination`

A share of each treated unit's effect lands in its nearest neighbours instead.
**The total effect is unchanged** (it just lands partly outside the treated
units), which is what hurts every control-based method.

| Field | Default | Meaning |
|---|---|---|
| `share` | `0` | Share of the effect that leaks, 0-1. |
| `n_neighbors` | `5` | How many nearest units can receive it. |
| `bandwidth_km` | `50` | How fast the leak fades with distance. Small = only the closest. |
| `max_distance_km` | `500` | Nothing leaks further (a treated unit with no neighbour in range keeps its effect). `null` = no limit. |

| User says | Set |
|---|---|
| "people cross the border", "local spillover" | `share` 0.2, `n_neighbors` 3, `bandwidth_km` 40, `max_distance_km` 150 |
| "national media leaks to everyone" | `share` 0.25, `n_neighbors` 1000, `bandwidth_km` 5000, `max_distance_km` null |
| "use a buffer zone" | nothing to set: whenever `share > 0` (and the lift is not 0) the run reports GeoX **twice**, with all controls and with a buffer that drops the controls that received leaked effect |

Contamination needs unit coordinates (automatic, except with `units_file`: add
`latitude` and `longitude`).

## `analysis` (Meridian GeoX)

| Field | Default | Meaning |
|---|---|---|
| `alpha` | `0.1` | 0.1 = 90% intervals; also the false-alarm rate of a significant call. |
| `min_r2` | `0.8` | GeoX will only treat a group its controls track at least this well before the test. Lowering it admits worse designs; do so knowingly. |
| `worlds` | `0` | Repeat the whole experiment over this many random worlds (a new history, a fresh GeoX design in each) for the false-alarm rate, power and interval coverage. About 15-20 seconds per world; use 100+ for conclusions. |
| `design_sweep` | none | `{"max_conversions_percent": [0.05, 0.1, 0.2], "test_periods": [14, 28, 42]}`: how GeoX's minimum detectable lift changes with the share treated and the test length. Runs on the history only (no test is simulated). |

## What a run produces

| File | Contents |
|---|---|
| `<name>_panel.csv` | What an analyst sees: date, unit, state, conversions. |
| `<name>_analyst_brief.json` | Test dates, treated units: everything an analyst needs except the truth. |
| `<name>_geography.csv`, `_membership.csv` | The units (and which zips form each). |
| `<name>_design.json` | The GeoX design. |
| `<name>_ANSWER_KEY.csv` | **Instructor only.** Every row with its counterfactual and incremental conversions. |
| `<name>_ANSWER_KEY.json` | **Instructor only.** Truth, GeoX results, scorecard, warnings, calibration report. |
| `<name>_ANSWER_KEY_lift_profile.csv` | **Instructor only.** True effect per period. |
| `<name>_worlds.csv`, `_design_sweep.csv` | When requested. |
| `<name>_spec.resolved.json` | The full, re-runnable spec. |
| `<name>.ipynb` | Colab notebook that reproduces the run (made by `make_notebook.py`). |

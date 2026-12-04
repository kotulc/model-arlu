---
title: Guide
description: How the framework fits together, how to inspect a simulation, and how to extend it.
---

# Guide

The framework has two halves that share one set of equations and defaults:

| Half | Language | Job |
|---|---|---|
| Research | Python (`arlu/`) | Reference model, stimuli, simulation, experiments |
| Display | JavaScript (`site/components/`) | Live dashboard on this site, built by MndSite |

Python is the source of truth. The browser copy exists only so sliders can rerun the
model live on a static site; `scripts/parity.py` checks that the two agree.

## Repository map [#map]

| Path | Contents |
|---|---|
| `configs/default.json` | Default parameters, read by Python and checked against the browser copy |
| `arlu/model.py` | `Params`, `State`, `rates`, `step`: the equations |
| `arlu/stimuli.py` | Pixel-grid stimuli: `frame`, `train`, `protocol`, `concat`; `cycle` rotates patterns |
| `arlu/simulate.py` | `run` (records histories), `convergence`, `Unstable` |
| `arlu/experiments.py` | One `exp_*` function per protocol experiment |
| `scripts/dashboard.py` | Builds the site if sources changed, serves it, opens the dashboard |
| `scripts/parity.py` | Runs both copies under Node and Python and compares them |
| `site/components/arlu.js` | Browser port of the model, stimuli, and `simulate(params, blocks)` |
| `site/components/Dashboard.jsx` | Dashboard page: rerun on change, playback, figure, cards |
| `site/components/neuron.jsx` | Neuron illustration and the figure `LAYOUT` overlays align to |
| `site/components/controls.jsx` | Icon buttons, slider groups, protocol editor, timeline |
| `site/components/charts.jsx` | `Trace` (whole run, playhead, hover, seek) and `Grid` (pixel map) |
| `site/components/presets.js` | Preset protocols and parameters with their recorded results |
| `site/assets/neuron.svg` | Site icon |
| `docs/` | Site pages: introduction, dashboard, framework, studies, background |
| `mndsite.yaml` | Site config: navigation, theme, findings feed, components, assets |

## Data flow [#data-flow]

```text
configs/default.json ──> Params ─┐
stimuli.train(pattern) ──> X ────┼──> simulate.run ──> history dict ──> experiment metrics
                                 │        └─ step() per dt, from the previous state
State.rest(n, params) ───────────┘

Browser: params + blocks ──> simulate() on every change ──> stored run ──> playback ──> SVG
```

## Python core [#python]

### Equations to code [#equations-to-code]

`model.rates(state, x, params)` computes every derivative from the current state.
`model.step` applies one Euler step, clips to bounds, and reports the overshoot.

| Equation | Code in `rates` |
|---|---|
| `dhᵢ/dt = ηₕ(1 − R)xᵢ − λₕhᵢ` | `dh = P.eta_h * (1 - R) * x - P.lambda_h * state.h` |
| `dzᵢ/dt = η_z R xᵢ y − λ_z zᵢ` | `dz = P.eta_z * R * x * y - P.lambda_z * state.z` |
| `dwᵢ/dt = η_w Rᵖ zᵢ − λ_w wᵢ` | `dw = P.eta_w * R ** P.p * state.z - P.lambda_w * state.w` |
| `C = meanᵢ(\|dh\| + \|dz\| + \|dw\|)` | `C = (abs(dh) + abs(dz) + abs(dw)).mean()` |
| `dR/dt = ρ(1 − R) − R(cₐy + cₚC)` | `dR = P.rho * (1 - R) - use` |
| `τ_y dy/dt = −y + f(u − θ)` | `dy = (activation(drive(...) - P.theta, P.gain) - y) / P.tau_y` |

### Simulation output [#history]

`simulate.run(params, X, dt, state=None, every=1)` returns a dict. `X` has shape
`(steps, 100)`; every key below is sampled every `every` steps.

| Key | Shape | Meaning |
|---|---|---|
| `t` | `(k,)` | Time in seconds |
| `R`, `y` | `(k,)` | Resources, activation |
| `u` | `(k,)` | Net drive `Σ w_eff x` |
| `C`, `use` | `(k,)` | Mean plasticity magnitude, resource consumption rate |
| `h`, `z`, `w` | `(k, 100)` | Per-synapse state; reshape a row to `(10, 10)` for the pixel layout |
| `final` | `State` | State after the last step, for chaining runs |

`run` raises `Unstable` if a value turns non-finite or a step overshoots a bound by
more than `tolerance`, which usually means `dt` is too large.

### Experiments [#experiments]

Each `exp_*(P)` function builds inputs, runs them, and returns a dict of metrics.
`chain(P, *blocks)` runs input blocks back to back, carrying state, for protocols like
"train, rest, recall". `peaks(H, period)` gives the peak `y` per stimulus period.

```bash
python -m arlu.experiments                  # all
python -m arlu.experiments spacing cost     # selected
```

## Inspecting a run [#inspecting]

From the repository root:

```python
from arlu import stimuli
from arlu.experiments import chain, flash, peaks, rest
from arlu.model import Params
from arlu.simulate import run

P = Params.load()                      # defaults
P2 = Params.load(c_p=0.5, theta=0.05)  # overrides

H = run(P, stimuli.train("loom", 120, 0.01), 0.01, every=10)
H["y"].max(), H["R"].min()             # headline numbers
H["h"][-1].reshape(10, 10).round(2)    # final suppression map
peaks(H, 10)                           # response per presentation

A, B, C = chain(P, flash(200), rest(200), flash(100))  # habituate, rest, recall
```

Useful checks while iterating:

| Question | Look at |
|---|---|
| Is the neuron responding? | `H["u"]` against `P.theta` |
| Why is `R` low? | `H["use"]` split: `H["R"] * P.c_a * H["y"]` vs `H["R"] * P.c_p * H["C"]` |
| Which synapses learned? | `H["final"].w.reshape(10, 10)` |
| Is `dt` small enough? | `convergence(P, make_X, [0.02, 0.01, 0.005])` |

## Dashboard internals [#dashboard]

| Piece | Behavior |
|---|---|
| Protocol | A list of blocks `{pattern, length, duration, period, amplitude}` run back to back from rest |
| Rerun | `useMemo` calls `simulate(params, blocks)` whenever either changes (~50 ms for 300 s) |
| Stored run | Scalars and per-synapse arrays sampled every ≥ 0.1 s, at most 4,000 samples |
| Playback | A wall-clock playhead (seconds × speed) indexes the stored run; seeking just moves it |
| Timeline | Labeled protocol blocks; one bar per stimulus presentation, tinted by pattern in a cycle; click or drag to seek |
| `Figure` | `NeuronArt`, then overlays at `LAYOUT` positions: input `x` on top, weights `w_eff` over the dendrites, framed whole-run `R` and `y` traces over the soma and below the terminals |
| Side tabs | **State**: `h`, `z`, `w`, resource-use panels at the playhead; **Parameters**: model sliders |
| Scales | Maps use the run-wide maximum, so brightness is comparable across time |
| Presets | Replace both the protocol and parameters (defaults plus overrides) and restart playback |
| Noise | Seeded per block, so a protocol reruns identically |

The neuron art draws every shape twice, a thick outline pass then a fill pass, so
overlapping branches merge into one outline. Its geometry is fixed by seeds in `neuron.jsx`:

| Part | Source |
|---|---|
| Dendritic crown | Tips scattered in the `CROWN` dome around the input screen, then branched by direction |
| Soma, axon, terminals | `LAYOUT.soma`, `LAYOUT.axon`, and `TERMINAL_TIPS` |

MndSite builds in this project's generated `.mndsite/` workspace (gitignored), copying
`site/components/` into it; `docs/dashboard.mdx` imports the component as `@site/Dashboard`.

```bash
python scripts/dashboard.py              # rebuilds only when docs/, site/, or configs/ changed
python scripts/dashboard.py --build      # force a rebuild
npx github:kotulc/mndsite#v0.4.0 dev    # live dev server: rebuilds on edits
```

## Common changes [#changes]

| Change | Steps |
|---|---|
| New default value | Edit `configs/default.json` and `DEFAULTS` in `arlu.js`; run `scripts/parity.py` |
| New parameter | Add to `Params`, the JSON, and `DEFAULTS`; use it in both `rates` and `step`; add a slider spec to `GROUPS` in `Dashboard.jsx` |
| Equation change | Edit `model.rates` and `arlu.js` `step` together; run parity, then the experiments |
| New stimulus | Add a branch to `stimuli.frame` and `arlu.js` `pixel`; add it to both `PATTERNS` and to `STIMULI` labels |
| New preset | Add an entry to `presets.js`; record its result from a Python run |
| New experiment | Add an `exp_name(P)` function returning a metrics dict |
| New finding | Add a dated page under `docs/studies/` |

## Verification [#verification]

| Check | Command | Expect |
|---|---|---|
| Ports agree | `python scripts/parity.py` | Errors near 1e-16, defaults match |
| Behavior | `python -m arlu.experiments` | Compare against the latest finding |
| Site | `python scripts/dashboard.py` | Traces move, no console errors |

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
| `arlu/stimuli.py` | Pixel-grid stimuli: `frame`, `phase_at`, `train`, `concat` |
| `arlu/simulate.py` | `run` (records histories), `convergence`, `Unstable` |
| `arlu/experiments.py` | One `exp_*` function per protocol experiment |
| `scripts/parity.py` | Runs both copies under Node and Python and compares them |
| `site/components/arlu.js` | Browser port of `model.py` and `stimuli.py` |
| `site/components/NeuronDashboard.jsx` | Animation loop, neuron figure, cards, sliders |
| `site/components/charts.jsx` | `Trace` (line plus hover) and `Grid` (pixel map) |
| `docs/` | Site pages: dashboard, guide, model, findings, concept |
| `mndsite.yaml` | Site config: navigation, theme, findings feed, component folder |

## Data flow [#data-flow]

```text
configs/default.json ──> Params ─┐
stimuli.train(pattern) ──> X ────┼──> simulate.run ──> history dict ──> experiment metrics
                                 │        └─ step() per dt, from the previous state
State.rest(n, params) ───────────┘

Browser: DEFAULTS + stimulus(cfg) ──> step() in requestAnimationFrame ──> trace buffers ──> SVG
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
| `DT`, `SAMPLE`, `WINDOW` | 0.01 s steps; a trace sample every 10 steps; 1,200 samples (120 s) kept |
| `init` | Fresh state, stimulus source, empty trace buffers |
| `advance(sim, P, seconds)` | Runs whole `DT` steps, carrying the remainder to the next frame |
| Animation loop | Each frame advances by wall time × speed (capped at 50 ms) and redraws |
| Refs, not state | Simulation, parameters, and stimulus live in `useRef`; sliders mutate them in place and the loop reads them live |
| `Neuron` | SVG outline; input `Grid` on the dendrites, `R` trace clipped to the soma, `y` trace on the axon |
| `Card` | Per-synapse map (scaled to its current max) beside the synapse-mean trace |

The site build copies `site/components/*.js(x)` into MndSite's `components/custom/`,
and `docs/neuron.mdx` imports the dashboard from there.

```bash
cd ../mndsite
node scripts/cli.js build --config ../model-arlu/mndsite.yaml
python -m http.server 8765 --directory ../model-arlu/dist   # open /neuron/
```

## Common changes [#changes]

| Change | Steps |
|---|---|
| New default value | Edit `configs/default.json` and `DEFAULTS` in `arlu.js`; run `scripts/parity.py` |
| New parameter | Add to `Params`, the JSON, and `DEFAULTS`; use it in both `rates` and `step`; add a slider spec in `GROUPS` |
| Equation change | Edit `model.rates` and `arlu.js` `step` together; run parity, then the experiments |
| New stimulus | Add a branch to `stimuli.frame` and `arlu.js` `pixel`; add the name to both `PATTERNS` |
| New experiment | Add an `exp_name(P)` function returning a metrics dict |
| New finding | Add a dated page under `docs/findings/` |

## Verification [#verification]

| Check | Command | Expect |
|---|---|---|
| Ports agree | `python scripts/parity.py` | Errors near 1e-16, defaults match |
| Behavior | `python -m arlu.experiments` | Compare against the latest finding |
| Site | MndSite build, then open `/neuron/` | Traces move, no console errors |

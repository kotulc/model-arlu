---
title: User Guide
description: How the framework fits together, how to inspect and record a simulation, and how to extend it.
---

# User Guide

The framework has two halves that share one set of equations and defaults:

| Half | Language | Job |
|---|---|---|
| Research | Python (`arlu/`) | Reference model, stimuli, simulation, checks, experiments |
| Display | JavaScript (`site/components/`) | Live dashboard on this site, built by MndSite |

Python is the source of truth. The browser copy exists only so sliders can rerun the
model live on a static site; `scripts/parity.py` checks that the two agree. The current
model is [v1](/models/v1); earlier versions live under [Model versions](/models).

## Repository map [#map]

| Path | Contents |
|---|---|
| `configs/default.json` | The eight intrinsic parameters, read by Python and checked against the browser copy |
| `arlu/model.py` | `Params`, `State`, `preference`, `activation`, `allocation`, `rates`, `step`, `MODEL` |
| `arlu/stimuli.py` | Pixel-grid stimuli: `frame`, `train`, `protocol`, `concat`; `cycle` rotates patterns |
| `arlu/simulate.py` | `run` (discrete and windowed), `reference` (RK45), `distance`, `Unstable` |
| `arlu/checks.py` | Property checks: invariants, limits, spec claims; pass or fail |
| `arlu/experiments.py` | One `exp_*` function per experiment; `--save` writes JSON records |
| `results/<study>/` | Saved check and experiment records behind each study |
| `scripts/dashboard.py` | Builds the site if sources changed, serves it, opens the dashboard |
| `scripts/parity.py` | Runs both copies under Node and Python and compares them |
| `site/components/arlu.js` | Browser port of the model, stimuli, and `simulate(params, blocks)` |
| `site/components/Dashboard.jsx` | Dashboard page: rerun on change, playback, figure, cards |
| `site/components/neuron.jsx` | Neuron illustration and the figure `LAYOUT` overlays align to |
| `site/components/controls.jsx` | Icon buttons, slider groups, protocol editor, timeline |
| `site/components/charts.jsx` | `Trace` (whole run, signed ranges, playhead, seek) and `Grid` (pixel map, diverging) |
| `site/components/presets.js` | Preset protocols and parameters with their recorded results |
| `docs/models/` | One folder per model version: specification, rationale, design log |
| `docs/_assets/diagrams/` | Diagrams embedded in the pages |
| `notes/` | Source notes behind each model version, kept outside the site |
| `mndsite.yaml` | Site config: navigation, theme, feed, facets, components, assets |

## Data flow [#data-flow]

```text
configs/default.json ──> Params ─────┐
stimuli.train(pattern) ──> X ────────┼──> simulate.run ──> history dict ──> metrics ──> results/*.json
                                     │        └─ step() per h, from one snapshot
State.rest(n, w0) ───────────────────┘

Browser: params + blocks ──> simulate() on every change ──> stored run ──> playback ──> SVG
```

## Python core [#python]

### Equations to code [#equations-to-code]

`model.rates(state, x, t, P)` is the continuous right-hand side. `model.step` applies one
frozen-coefficient exponential update from the same snapshot and returns the snapshot used.

| Equation | Code |
|---|---|
| `p = (sin(2πft + φ) + b) / (1 + \|b\|)` | `preference(t, P)` |
| `y = 1[R Σ wᵢxᵢ ≥ sN]` | `activation(w, x, R, P)`, `threshold(n, P)` |
| `D = 1 + Σ\|zⱼ\|`, `k = ηR/D`, `qᵢ = k zᵢ` | `allocation(z, R, P)` returns `k, q, L` |
| `ẇᵢ = [qᵢ]₊(1 − wᵢ) − [−qᵢ]₊wᵢ` | `rates`: `dw`; `step`: rate `\|q\|`, target 1 or 0 |
| `żᵢ = ηRxᵢ(p − zᵢ) − qᵢ` | `rates`: `dz`; `step`: rate `A + k`, target `Ap/(A + k)` |
| `Ṙ = ρ(1 − R) − cₐRy − c_w Σ\|qᵢ\|` | `rates`: `dR`; `step`: rate `ρ + cₐy + c_wηL`, target `ρ/a` |

### Simulation output [#history]

`simulate.run(params, X, h, state=None, t0=0, window=1, every=1, w0=0.5)` returns a dict.
`X` has shape `(steps, 100)`; every key below is sampled every `every` steps from the
start-of-step snapshot.

| Key | Shape | Meaning |
|---|---|---|
| `t` | `(k,)` | Time in seconds |
| `R`, `y`, `p` | `(k,)` | Resources, activation (0 or 1), preference |
| `Q`, `use` | `(k,)` | Total allocation `Σ\|q\|`, resource consumption rate |
| `w`, `z` | `(k, 100)` | Committed weights and tags; reshape a row to `(10, 10)` |
| `final` | `State` | State after the last step, for chaining runs |
| `seconds` | float | Wall-clock runtime |

`run` raises `Unstable` if a state turns non-finite or leaves its bounds; nothing is clipped.
`simulate.reference(params, X, h)` integrates the same input with RK45 and returns
`final` and `seconds`, for convergence checks.

### Checks and experiments [#experiments]

| Command | Runs |
|---|---|
| `python -m arlu.checks` | All property checks; exits 1 if any fails |
| `python -m arlu.experiments` | All experiments |
| `python -m arlu.experiments phase contradiction` | Selected experiments |

Each `exp_*(P)` builds inputs, runs them, and returns a dict of metrics. `chain(P, *blocks)`
runs input blocks back to back, carrying state and time. `pulses(T, center, mask)` places
short pulses at a chosen phase; `peak_time(P, ±1)` gives the preference's peaks.

## Recording results [#recording]

A study is a dated page plus the records behind it.

1. Commit the code to be tested, so records carry a clean commit (`"dirty": false`).
2. Run `python -m arlu.checks --save <study>` and `python -m arlu.experiments --save <study>`.
3. Add `docs/studies/<study>.md` with `date`, `model`, and `tags`; use **Setup**, **Results**,
   **Findings**, and **Open questions** sections, as in [Model v1 Baseline](/studies/v1-baseline).
4. Update preset results in `presets.js` if the dashboard cases changed.

| Record field | Meaning |
|---|---|
| `experiment`, `about` | Name and docstring |
| `model`, `commit`, `dirty` | Model version, short commit, and whether `arlu/` or `configs/` had uncommitted changes |
| `params`, `settings` | Intrinsic parameters; execution settings (`h`, `w0`, `window`) |
| `runtime_s`, `metrics` | Wall-clock time; the experiment's metrics |

To start a new model version, follow [How versions are recorded](/models#recording).

## Inspecting a run [#inspecting]

From the repository root:

```python
from arlu import stimuli
from arlu.experiments import GROUP_A, chain, pulses, peak_time
from arlu.model import Params
from arlu.simulate import run

P = Params.load()                    # defaults
P2 = Params.load(b=0.5, s=0.05)      # overrides, validated

H = run(P, stimuli.train("loom", 120, 0.01), 0.01, every=10)
H["y"].mean(), H["R"].min()          # firing fraction, deepest depletion
H["final"].w.reshape(10, 10).round(2)  # learned weight map

A, B = chain(P, pulses(200, peak_time(P), GROUP_A), pulses(200, peak_time(P, -1), GROUP_A))
```

Useful checks while iterating:

| Question | Look at |
|---|---|
| Is the neuron firing? | `H["y"].mean()`; drive `R Σwx` against `threshold(100, P)` |
| Why is `R` low? | `H["use"]`, split: `P.c_a * R * y` vs `P.c_w * H["Q"]` |
| Which way will weights move? | Sign of `H["z"]` and `H["p"]` at stimulus times |
| Is `h` small enough? | `distance(run(...)["final"], reference(...)["final"])` at `h`, `h/2` |

## Dashboard internals [#dashboard]

| Piece | Behavior |
|---|---|
| Protocol | A list of blocks `{pattern, length, onset, duration, period, amplitude}` run back to back from rest |
| Rerun | `useMemo` calls `simulate(params, blocks)` whenever either changes (~50 ms for 300 s) |
| Stored run | Scalars and per-synapse arrays sampled every ≥ 0.1 s, at most 4,000 samples |
| Playback | A wall-clock playhead (seconds × speed) indexes the stored run; seeking just moves it |
| Timeline | Labeled protocol blocks; one bar per stimulus presentation, tinted by pattern in a cycle; click or drag to seek |
| `Figure` | `NeuronArt`, then overlays at `LAYOUT` positions: input `x` on top, weights `w` over the dendrites, framed whole-run `R` and `y` traces over the soma and below the terminals |
| Side tabs | **State**: `p`, `z` (signed map), `w`, resource-use panels; **Parameters**: the eight parameters plus initial weight `w₀` |
| Scales | Weights and `p` use fixed ranges; tag maps use the run-wide largest magnitude |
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
npx github:kotulc/mndsite#v0.5.0 dev    # live dev server: rebuilds on edits
```

## Common changes [#changes]

| Change | Steps |
|---|---|
| New default value | Edit `configs/default.json` and `DEFAULTS` in `arlu.js`; run `scripts/parity.py` |
| Equation, state, or parameter change | Start a new model version ([How versions are recorded](/models#recording)); edit `model.py` and `arlu.js` together; run checks, parity, experiments |
| New stimulus | Add a branch to `stimuli.frame` and `arlu.js` `pixel`; add it to both `PATTERNS` and to `STIMULI` labels |
| New preset | Add an entry to `presets.js`; record its result from a Python run |
| New check or experiment | Add a `check_name()` returning `(passed, detail)` or an `exp_name(P)` returning metrics |
| New finding | Save records and add a dated page under `docs/studies/` ([Recording results](#recording)) |

## Verification [#verification]

| Check | Command | Expect |
|---|---|---|
| Properties | `python -m arlu.checks` | All pass |
| Ports agree | `python scripts/parity.py` | Errors below 1e-6 (float32 storage), defaults match |
| Behavior | `python -m arlu.experiments` | Compare against the latest study |
| Site | `python scripts/dashboard.py` | Traces move, no console errors |

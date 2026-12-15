---
title: User Guide
description: How the framework fits together, how to inspect and record a simulation, and how to extend it.
---

# User Guide

> **Archived.** The current model is described under [Models](/models).

The framework has two halves that share one set of equations and defaults:

| Half | Language | Job |
|---|---|---|
| Research | Python (`arlu/`) | Reference model, stimuli, simulation, checks, experiments |
| Display | JavaScript (`site/components/`) | Live dashboard on this site, built by MndSite |

Python is the source of truth. The browser copy exists only so sliders can rerun the
model live on a static site; `scripts/parity.py` checks that the two agree. The current
model is [v3](/archive/models/v3) (draft); earlier versions live under [Model versions](/archive/models).

## Repository map [#map]

| Path | Contents |
|---|---|
| `configs/default.json` | The seven intrinsic parameters, read by Python and checked against the browser copy |
| `arlu/model.py` | `Params`, `State`, `drive`, `rates`, `step`, `THRESHOLD`, `MODEL` |
| `arlu/stimuli.py` | Pixel-grid stimuli: `frame`, `train`, `protocol`, `concat`; `cycle` rotates patterns |
| `arlu/simulate.py` | `initial` (weights, mask), `run` (steps), `reference` (RK45), `distance`, `Unstable` |
| `arlu/population.py` | Batched torch model on any device: `Layer` (M cells × N inputs × B copies), `Network` (stacked, optionally recurrent), `cell_params` (default or random cells), `device` |
| `arlu/record.py` | `record` a population run (sampled firing, episode timing, weight snapshots), `synchrony` χ, `residual` (stimulus-locked part removed) |
| `arlu/checks.py` | Property checks: invariants, limits, spec claims; pass or fail (v2; not yet ported) |
| `arlu/experiments.py` | One `exp_*` function per experiment; `--set` overrides parameters; `--save` writes JSON records (v2; not yet ported) |
| `results/<study>/` | Saved check and experiment records behind each study |
| `scripts/dashboard.py` | Builds the site if sources changed, serves it, opens the dashboard |
| `scripts/parity.py` | Runs both copies under Node and Python and compares them |
| `scripts/batch_parity.py` | Compares the batched model with `arlu/model.py`, cell by cell (recurrent two-layer network, float64) |
| `scripts/batch_bench.py` | Batched model throughput on the best device |
| `scripts/population.py` | Named population experiments; writes replay files to `site/assets/populations/` |
| `site/components/arlu.js` | Browser port of the model, stimuli, and `simulate(params, blocks)` |
| `site/components/V3Dashboard.jsx` | Dashboard page: rerun on change, playback, figure, cards |
| `site/components/V3Population.jsx` | Population replay page: rasters, population rate and synchrony, receptive fields, per-cell scatters |
| `site/components/neuron.jsx` | Neuron illustration and the figure `LAYOUT` overlays align to |
| `site/components/controls.jsx` | Icon buttons, slider groups, protocol editor, timeline |
| `site/components/charts.jsx` | `Trace` (whole run, signed ranges, playhead, seek, dashed) and `Grid` (pixel map, diverging) |
| `site/components/v3-presets.js` | Preset protocols, parameters, and initial weights with their measured results |
| `docs/models/` | One folder per model version: specification, rationale, design log |
| `docs/_assets/diagrams/` | Diagrams embedded in the pages |
| `notes/` | Source notes behind each model version, kept outside the site |
| `mndsite.yaml` | Site config: navigation, theme, feed, facets, components, assets |

## Data flow [#data-flow]

```text
configs/default.json ──> Params ─────┐
stimuli.train(pattern) ──> X ────────┼──> simulate.run ──> history dict ──> metrics ──> results/*.json
                                     │        └─ step() per h, from one snapshot
initial(n, w0, spread, density) ─────┘

Browser: params + blocks ──> simulate() on every change ──> stored run ──> playback ──> SVG
```

## Python core [#python]

### Equations to code [#equations-to-code]

`model.rates` gives every time derivative from one state; `model.step` advances one timestep
from the same snapshot and returns it with the new state.

| Equation | Code |
|---|---|
| `d = Σ mᵢwᵢuᵢxᵢ + bv`; `y` on at `d ≥ 1`, off below `1 − β` | `drive(state, x, P)` reads the latch `state.y`; `THRESHOLD` |
| `u̇ᵢ = ρ(1 − uᵢ) − cₐ y mᵢxᵢuᵢ`; `v̇ = ρ(1 − v) − cₐ y v` | `rates`; `step`: exact exponential steps toward `ρ/(ρ + cₐ y mᵢxᵢ)` (the bias: input always 1) |
| `Ṙ = ρ(1 + s̄ − R) − cₐ y R`, `s̄` = mean `aᵢ` of active inputs | `rates`; `step` by Euler |
| `ẇᵢ = (aᵢ/τ)(R − d)/Σmⱼxⱼ² + λ y mᵢ[xᵢ = 0][Σmⱼxⱼ > 0](w⁰ᵢ − wᵢ)`, `aᵢ = mᵢxᵢuᵢ` | `rates`; `step` by Euler, unbounded; resting weights `state.w0` |
| `ẇ⁰ᵢ = κ mᵢ(wᵢ − w⁰ᵢ)` | `rates`; `step` by Euler (consolidation) |
| Latch `y` | `step` stores the activation used in the new state |

### Simulation output [#history]

`simulate.run(params, X, h, state=None, t0=0, every=1, w0=0.0, spread=1.0, density=1.0,
seed=0)` returns a dict. `X` has shape `(steps, 100)`; initial weights are uniform in
`w0 / density ± spread`, also the resting weights. Keys are sampled every `every` steps from the
start-of-step snapshot.

| Key | Shape | Meaning |
|---|---|---|
| `t` | `(k,)` | Time in seconds |
| `R`, `v`, `y`, `d` | `(k,)` | Target drive, bias resource, activation (0 or 1), drive |
| `w`, `u` | `(k, 100)` | Weights, synaptic resources; reshape a row to `(10, 10)` |
| `final` | `State` | State after the last step, for chaining runs |
| `seconds` | float | Wall-clock runtime |

`run` raises `Unstable` if a state turns non-finite or leaves its bounds; nothing is clipped.
`simulate.reference(params, X, h)` integrates `R`, `v`, `u`, `w`
with RK45 between input changes and firing switches, holding the latch fixed within each run,
and returns `final` and `seconds`.

### Checks and experiments [#experiments]

Both still target v2 and fail to import on branch `model-v3`; they are ported once the v3
design settles.

| Command | Runs |
|---|---|
| `python -m arlu.checks` | All property checks; exits 1 if any fails |
| `python -m arlu.experiments` | All experiments |
| `python -m arlu.experiments phase contradiction` | Selected experiments |
| `python -m arlu.experiments phase --set tau=2` | Experiments with overridden parameters (recorded in each record) |

Each `exp_*(P)` builds inputs, runs them, and returns a dict of metrics. `chain(P, *blocks)`
runs input blocks back to back, carrying state and time. `pulses(T, center, mask)` places
short pulses at a chosen phase; `peak_time(P, ±1)` gives the preference's peaks.

### Populations on the GPU [#gpu]

`arlu/population.py` runs layers of cells as tensors on the device `device()` picks: a ROCm or
CUDA GPU, DirectML, else the CPU. GPU builds of torch live in their own environment, so the
default one stays CPU-only.

| Step | Command (AMD RX 9000 on Windows, gfx1200) |
|---|---|
| Environment | `py -3.13 -m venv %USERPROFILE%\.venvs\arlu-rocm` |
| Torch for ROCm | `python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1200]==2.15.0+rocm10.2.0" numpy scipy` |
| Check | `python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"` |
| Parity, throughput | `python scripts/batch_parity.py`, `python scripts/batch_bench.py` |

Measured on an RX 9060 XT (16 GB): about 1.5e9 synapse updates/s, 5–8× the CPU; small networks
are capped near 1500 steps/s by kernel launches. `torch.compile` needs Triton, which ROCm on
Windows lacks.

## Recording results [#recording]

A study is a dated page plus the records behind it.

1. Commit the code to be tested, so records carry a clean commit (`"dirty": false`).
2. Run `python -m arlu.checks --save <study>` and `python -m arlu.experiments --save <study>`.
3. Add `docs/studies/<study>.md` with `date`, `model`, and `tags`; use **Setup**, **Results**,
   **Findings**, and **Open questions** sections, as in [Model v2 Baseline](/archive/studies/v2-baseline).
4. Update preset results in `presets.js` if the dashboard cases changed.

| Record field | Meaning |
|---|---|
| `experiment`, `about` | Name and docstring |
| `model`, `commit`, `dirty` | Model version, short commit, and whether `arlu/` or `configs/` had uncommitted changes |
| `params`, `settings` | Intrinsic parameters; execution settings (`h`, `w0`, `density`, `target`) |
| `runtime_s`, `metrics` | Wall-clock time; the experiment's metrics |

To start a new model version, follow [How versions are recorded](/guide#recording).

## Inspecting a run [#inspecting]

From the repository root:

```python
from arlu import stimuli
from arlu.model import Params
from arlu.simulate import run

P = Params.load()                    # defaults
P2 = Params.load(tau=2, f=0.2)       # overrides, validated

H = run(P, stimuli.train("loom", 120, 0.01), 0.01, every=10, w0=0.5, spread=0)
H["y"].mean(), H["R"].min()          # firing fraction, deepest depletion
H["final"].w.reshape(10, 10).round(2)  # learned weight map
```

Useful checks while iterating:

| Question | Look at |
|---|---|
| Is the neuron firing? | `H["y"].mean()`; drive `H["d"]` against `H["th"]`, the drive needed to fire |
| Is it tracking the target? | `H["d"] − H["D"]` while input is on |
| Is it habituating? | `H["u"]` of the active inputs falling while it fires; firing settling to once per cycle |
| Is it under-active? | `H["R"]` rising above 1 while input is on |
| Which way will weights move? | Sign of `R − d` (`H["R"] − H["d"]`) while a synapse's input is on |
| Is `h` small enough? | `distance(run(...)["final"], reference(...)["final"])` at `h`, `h/2` |

## Dashboard internals [#dashboard]

| Piece | Behavior |
|---|---|
| Protocol | A list of blocks `{pattern, length, onset, duration, period, amplitude}` run back to back from rest |
| Rerun | `useMemo` calls `simulate(params, blocks)` whenever either changes (~50 ms for 300 s) |
| Stored run | Scalars and per-synapse arrays sampled every ≥ 0.1 s, at most 4,000 samples; `yr` is the firing rate over each sample (a point sample of `y` aliases) |
| Playback | A wall-clock playhead (seconds × speed) indexes the stored run; seeking just moves it. The *traces* menu sets the window: 30 s, 60 s, or 5 min around the playhead, or the whole run |
| Timeline | Labeled protocol blocks; one bar per stimulus presentation, tinted by pattern in a cycle; click or drag the lane to seek; drag the ruler to zoom every trace to an interval (click it or *Show all* to reset) |
| `Figure` | `NeuronArt`, then overlays at `LAYOUT` positions: input `x` on top, weights `w` over the dendrites, framed `R` (on [0, 3]) and `y` traces of the shown interval over the soma and below the terminals; the axis line reads drive, target, and threshold at the playhead |
| Side tabs | **State**: `u` (bias resource `v` faint), `w`, credit `c = xᵢuᵢ(R − d)`, and `d` with target `R` faint and the threshold dotted, in rows level with the figure's `x`, weights, `R`, `y`; **Parameters**: the seven parameters, a *Random cell* button (rates, `β`, `λ`, and `κ` drawn ×/÷2 around the defaults, `b` log-uniform in [1/6, 1.2]), plus initial weight `w₀/density ± spread` and connection density |
| Scales | Fixed: `u` on [0, 1], `w` on ±1, `c` on ±2, `d` on [−1, 3]. Every trace, in the figure and the panels, shows the *traces* window around the playhead, or the zoomed interval. Each panel keeps a left column for its map (or a single block holding the current value), so all traces start at the same x |
| Presets | Replace the protocol, parameters, and initial weights (defaults plus overrides) and restart playback |
| Noise | Seeded per block, so a protocol reruns identically |

The neuron art draws every shape twice, a thick outline pass then a fill pass, so
overlapping branches merge into one outline. Its geometry is fixed by seeds in `neuron.jsx`:

| Part | Source |
|---|---|
| Dendritic crown | Tips scattered in the `CROWN` dome around the input screen, then branched by direction |
| Soma, axon, terminals | `LAYOUT.soma`, `LAYOUT.axon`, and `TERMINAL_TIPS` |

MndSite builds in this project's generated `.mndsite/` workspace (gitignored), copying
`site/components/` into it; `docs/archive/dashboards/v3-cell.mdx` imports the component as `@site/V3Dashboard`.

```bash
python scripts/dashboard.py              # rebuilds only when docs/, site/, or configs/ changed
python scripts/dashboard.py --build      # force a rebuild
# Live dev server: see the current guide
```

## Common changes [#changes]

| Change | Steps |
|---|---|
| New default value | Edit `configs/default.json` and `DEFAULTS` in `arlu.js`; run `scripts/parity.py` |
| Equation, state, or parameter change | Start a new model version ([How versions are recorded](/guide#recording)); edit `model.py` and `arlu.js` together; run checks, parity, experiments |
| New stimulus | Add a branch to `stimuli.frame` and `arlu.js` `pixel`; add it to both `PATTERNS` and to `STIMULI` labels |
| New preset | Add an entry to `presets.js`; record its result from a run of `simulate` (Node or Python) |
| New check or experiment | Add a `check_name()` returning `(passed, detail)` or an `exp_name(P)` returning metrics |
| New finding | Save records and add a dated page under `docs/studies/` ([Recording results](#recording)) |

## Verification [#verification]

| Check | Command | Expect |
|---|---|---|
| Properties | `python -m arlu.checks` | All pass |
| Ports agree | `python scripts/parity.py` | Errors below 1e-6 (float32 storage), defaults match |
| Batched model agrees | `python scripts/batch_parity.py` | No activation mismatches, state errors near 1e-16 |
| Behavior | `python -m arlu.experiments` | Compare against the latest study |
| Site | `python scripts/dashboard.py` | Traces move, no console errors |

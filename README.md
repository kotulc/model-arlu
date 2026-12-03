# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one rate neuron whose suppression,
association, and consolidation rates are gated by a single finite resource pool.

| Part | Purpose |
|---|---|
| [arlu/](arlu/) | Python reference model, stimuli, simulation, and experiments (NumPy only) |
| [configs/default.json](configs/default.json) | Default parameters, shared by Python and the dashboard |
| [site/components/](site/components/) | Browser port of the model and the live dashboard (React, no extra deps) |
| [docs/](docs/) | MndSite content: dashboard page, model page, concept docs |
| [scripts/parity.py](scripts/parity.py) | Checks the browser port matches the Python model |

## Model

```text
dR/dt     = ρ(1 − R) − R(cₐ y + cₚ C)        C = Σᵢ |dhᵢ/dt| + |dzᵢ/dt| + |dwᵢ/dt|
dhᵢ/dt    = ηₕ (1 − R) xᵢ − λₕ hᵢ
dzᵢ/dt    = η_z R xᵢ y − λ_z zᵢ
dwᵢ/dt    = η_w Rᵖ zᵢ − λ_w wᵢ
τ_y dy/dt = −y + tanh(g · max(Σᵢ (wᵢ + zᵢ) e^(−hᵢ) xᵢ − θ, 0))
```

- Forward Euler, `dt = 0.01 s`, all updates from the previous state.
- States are clipped to bounds; `simulate.run` raises `Unstable` on NaN or a large overshoot.
- Input: a 10×10 pixel stimulus, one synapse per pixel (flash, loom, bar, dot, noise).

## Usage

```bash
python -m arlu.experiments              # all experiments (~1 min)
python -m arlu.experiments habituation  # one experiment
python scripts/parity.py                # Python vs browser model
```

Dashboard, built from a sibling [mndsite](https://github.com/kotulc/mndsite) checkout:

```bash
cd ../mndsite
node scripts/cli.js build --config ../model-arlu/mndsite.yaml
python -m http.server 8765 --directory ../model-arlu/dist   # open /neuron/
```

## Observations (default parameters)

| Experiment | Result | Hypothesis |
|---|---|---|
| Resting | `y = 0`, `R = 1` | Holds |
| Impulse | Peak `y = 0.77`; `R` back above 0.99 after ~95 s | Holds |
| Habituation | Response falls to 6% by the 5th flash, settles near 12% | Holds |
| Spontaneous recovery | After 200 s rest, response is 110% of naive | Holds, plus potentiation |
| Rehabituation savings | Not faster than the first habituation | **Fails** |
| Intensity | Stronger input gives more `h` and deeper `R` depletion | Holds |
| Weak stimuli | Barely habituate: suppression needs global depletion | **Opposite of classic habituation** |
| Input specificity | `h` confined to stimulated pixels | Holds by construction |
| Spacing | Spaced: ~25× more `w`, ~3.5× more `w` per resource | Holds |
| Retention (1 h rest) | `z` gone; `w` gain mostly lost; `w₀` itself decays | Weak |
| Stability (1 h, 30 s period) | `w` grows 7.5× and `y` saturates | **Unbounded growth** |
| Plasticity cost | `cₚ ≥ 0.003`: suppression's cost keeps `R` low, `h` runs away, `y = 0` | **Runaway mode** |
| Timestep | First-order convergence (error halves with `dt`) | Holds |

## Design notes and open issues

- The model exists twice (Python for research, JS for the live dashboard). Defaults live in
  `configs/default.json`; `scripts/parity.py` fails if either side drifts.
- `C` sums over synapses, so plasticity cost scales with input count; decay terms also cost.
- `λ_w` decays weights toward 0, not `w₀`, so long inactivity erases baseline sensitivity.
- `θ` is fixed; the concept's adaptive threshold is not implemented.
- Moving stimuli converge more slowly in `dt` because edges are sampled per step.

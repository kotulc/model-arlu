---
title: Framework
description: What the framework contains, the principles behind it, and the research loop it supports.
---

# Framework
> **Archived.** The current model is described under [Models](/models).

The framework is a small, readable simulator for one ARLU neuron, plus the tools to run
experiments on it and publish the results. It favors interpretability over features: every
equation is visible in one module, and every run is reproducible from its parameters and
stimulus protocol.

## Components [#components]

| Component | Role | Where |
|---|---|---|
| Model | The equations of the current [model version](/archive/models): drive and firing hysteresis, synaptic depression, target drive, weights | `arlu/model.py` |
| Stimuli | 10×10 pixel patterns (flash, top, bottom, loom, bar, dot, noise, cycle) and protocols | `arlu/stimuli.py` |
| Simulation | Steps the model through a protocol (discrete or RK45 reference) and records histories | `arlu/simulate.py` |
| Checks | Property checks of invariants and spec claims, pass or fail (v2; not yet ported to v3) | `arlu/checks.py` |
| Experiments | Named protocols that each return a few metrics (v2; not yet ported to v3) | `arlu/experiments.py` |
| Results | Saved JSON records behind each study, with model version and commit | `results/` |
| Dashboard | Browser copy of the model, rerun live as parameters change | `site/components/` |
| Site | These pages, built by MndSite and published to GitHub Pages | `docs/`, `mndsite.yaml` |

## Principles [#principles]

| Principle | In practice |
|---|---|
| Python is canonical | The browser copy exists only for the live dashboard; `scripts/parity.py` checks they agree |
| One place per equation | `model.py` holds the equations: `rates` (continuous) and `step` (its exponential form) |
| Local signals only | Each synapse sees its input and resource, the drive, the target, and the cell's firing |
| Reproducible runs | Fixed seeds for noise; a protocol, parameters, and settings fully define a run |
| Versioned record | Each study names its model version; records carry the commit ([Model versions](/archive/models)) |
| Failures are results | Regimes that break are recorded in Studies, not tuned away |

## Research loop [#loop]

1. Explore on the [Dashboard](/archive/dashboards/v3-cell): load a preset or edit the protocol and parameters.
2. Make a change: edit the equations ([current model](/archive/models/v3)) in `arlu/model.py` and
   `site/components/arlu.js` together; an equation change starts a new model version.
3. Check it: run `python -m arlu.checks`, `scripts/parity.py`, then `python -m arlu.experiments`.
4. Record it: commit, save records with `--save`, and add a dated page under [Studies](/studies).

The [User guide](/archive/framework/user-guide) covers the code in detail: repository map, data
flow, recording results, inspecting a run, and common changes.

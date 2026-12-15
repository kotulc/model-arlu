---
title: Initial Characterization
description: First pass over the single-unit protocol with default parameters.
date: 2026-12-02
model: v0
tags: [single-unit, habituation, failure-modes]
---

# Initial characterization

> **Archived.** The current model is described under [Models](/models).

First run of the single-unit protocol with default parameters, on [model v0](/archive/models/v0).
Reproduce with `git checkout model-v0`, then `python -m arlu.experiments`.

## Setup [#setup]

| Item | Value |
|---|---|
| Inputs | 10×10 pixels, one excitatory synapse each, values in `[0, 1]` |
| Default stimulus | Whole-field flash, 2 s on, 10 s period |
| Integration | Forward Euler, `dt = 0.01 s` |
| Parameters | [Model defaults](/archive/models/v0#defaults) |
| Plasticity cost | `C` is the per-synapse mean (changed from the sum; `cₚ` rescaled ×100, dynamics unchanged) |

## Results [#results]

| Experiment | Measurement | Result | Hypothesis |
|---|---|---|---|
| Resting | `y` max, `R` min over 300 s | 0, 1.0 | Holds |
| Impulse | Peak `y`; time to `R > 0.99` | 0.77; 95 s | Holds |
| Habituation | Peak `y`: 1st, 5th, 30th flash | 0.77, 0.045, 0.089 | Holds; dips then settles at ~12% |
| Spontaneous recovery | First `y` after 200 s rest | 0.85 (110% of naive) | Holds, with potentiation |
| Rehabituation savings | 5th flash after rest vs naive 5th | 0.056 vs 0.045 | **Fails**: not faster |
| Intensity | Mean `h` at amplitude 0.25 / 1 / 2 | 0.38 / 1.95 / 4.53 | Holds |
| Input specificity | `h` in dot quadrant vs elsewhere | 0.030 vs 0 | Holds, but weak |
| Specificity, cross-test | Loom `y` after dot vs naive | 0.616 vs 0.625 | Too weak to matter |
| Spacing | `w` gain, massed (4 s) vs spaced (30 s) | 7.5e-4 vs 1.95e-2 | Holds: 26× more, 3.6× per resource |
| Retention | `w` gain after training, after 1 h rest | 4.6e-3 → 2.9e-4 | Weak |
| Stability | `w / w₀` after 1 h spaced flashes | 7.6, `y` → 0.97 | **Unbounded growth** |
| Plasticity cost | Last `y` at `cₚ` = 0.2 / 0.3 / 1.0 | 0.012 / 0 / 0 | **Runaway above ~0.3** |
| Timestep | Error at `dt` 0.04 / 0.02 / 0.01 | 1.7e-4 / 8.2e-5 / 3.6e-5 | First-order convergence |

## Interpretation [#interpretation]

| Observation | Mechanism |
|---|---|
| Habituation overshoots, then partly recovers | `h` builds while `R` is low; as `R` recovers, suppression growth slows and decay catches up |
| Recovery exceeds the naive response | Residual `z` consolidates into `w` while `R` refills |
| No rehabituation savings | `h` decays fully at rest and leaves no trace; potentiated `w` makes rehabituation slower |
| Weak stimuli barely habituate | Suppression grows with global depletion `(1 − R)`, and weak inputs barely deplete `R` |
| Spaced training is more efficient | `R` refills between presentations, and consolidation scales with `R²` |
| Weights grow without bound | Hebbian loop `w → y → z → w`; `R` fully recovers between spaced flashes, so nothing limits it |
| Cost runaway | Suppression's own cost depletes `R`, which accelerates suppression; `y = 0` does not stop it |
| Retention is weak | `λ_w` decays `w` toward 0, so `w₀` and learned gains fade together |

## Failure modes [#failure-modes]

1. **Unbounded weight growth** under spaced, resourced stimulation.
2. **Suppression runaway** when `cₚ ≳ 0.3`: positive feedback between depletion and `h`.
3. **Understimulation**: the default dot (4 px) never crosses `θ`, so it can neither learn nor habituate.
4. **Baseline erosion**: long inactivity decays `w₀` itself.

## Open questions [#open-questions]

| Question | Candidate change to test |
|---|---|
| Should suppression track local overload rather than global depletion? | Gate `dh` by `x·y` or a refractory signal instead of `(1 − R)` |
| How should weights be bounded? | Oja normalization, a BCM threshold, or a consolidation budget |
| Should decay costs count toward `C`? | Compare active-update-only costs |
| Should `w` decay toward `w₀`? | `−λ_w (w − w₀)` |
| Should drive be normalized like `C`? | Mean drive makes `θ` independent of input count |

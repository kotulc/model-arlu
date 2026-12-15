---
title: Model v1 Baseline
description: "First run of model v1: invariants hold, phase sets the sign of learning, and the hard threshold chatters under sustained input."
date: 2026-12-04
model: v1
tags: [single-unit, baseline, numerics, temporal-preference]
---

# Model v1 baseline characterization

> **Archived.** The current model is described under [Models](/models).

First pass over [model v1](/archive/models/v1) against its specification: 12 property checks and
12 experiments at provisional defaults. Every check passes. Learning follows the
temporal preference as designed. Three behaviors need decisions before population work:
threshold chatter, input-only learning, and a fixed threshold that small stimuli cannot reach.

## Setup [#setup]

| Item | Value |
|---|---|
| Model | [v1](/archive/models/v1), 8 parameters at [provisional defaults](/archive/models/v1#state) |
| Inputs | 10×10 pixels, one synapse each, `N = 100`, `θ = sN = 10` |
| Execution | Discrete exponential steps, `h = 0.01 s`, `w₀ = 0.5`, `z = 0`, `R = 1` |
| Phase convention | `p > 0` from 0–5 s and `p < 0` from 5–10 s of each 10 s period; group A is the top pixel row |
| Reproduce | `python -m arlu.checks` and `python -m arlu.experiments` |
| Records | [`results/v1-baseline/`](https://github.com/kotulc/model-arlu/tree/main/results/v1-baseline): one JSON per experiment with model, commit, parameters, settings, runtime |

## Checks [#checks]

All 12 [property checks](/archive/models/v1#validation) pass: bounds hold for random parameters up
to `η, ρ, c = 100`, `N = 2000`, and `h = 10`. `η = 0` freezes learning. Saturated weights
hold while their tags are still consumed and charged for. Error halves with `h` away from
the threshold.

## Results [#results]

| Experiment | Measurement | Result | Spec claim |
|---|---|---|---|
| Quiescence | `w`, `R`, `y` at rest; `\|z\|` 600 s after a tagging flash | Unchanged, 1, 0; `3e-85` | Holds |
| Phase | `Δw` of group A, pulses at 8 phases | `+0.27, +0.40, +0.40, +0.27, −0.27, −0.40, −0.40, −0.27` | Holds: sign and size follow `p` |
| Bias | `w` of group A after 200 s continuous input, `b = −1 / 0 / +1` | 0.005 / 0.49 / 0.995 | Holds: one-sided at `b = ±1` |
| Competition | `Δw` of A when 10 / 20 / 50 / 100 px are tagged together | 0.29 / 0.23 / 0.11 / 0.06 | Holds; `Q/ηR ≤ 0.98` |
| Contradiction | `w` of A after positive, negative, rest | 0.98 → 0.05 → 0.04 | Holds: full reversal, no drift elsewhere |
| Saturation | `w = 1` pulsed at the positive peak | `w` stays 1; tags consumed; resource used 0.85 vs 0 at `η = 0` | Holds |
| Fatigue | 120 s continuous whole field, then rest | `R` falls to 0.196, the threshold point; `y` on 82%, 178 switches; `R > 0.99` after 150 s rest | Holds, with chatter |
| Threshold | Largest lit area per pattern vs `θ = 10` | flash, loom 100; noise 29; bar 20; dot 4 | **Dot can never fire** |
| Patterns | `y` fraction / `w` mean, 300 s, `s = 0.1` | flash 0.20 / 0.71; loom 0.02 / 0.74; bar 0 / 0.75; dot 0 / 0.55; noise 0.006 / 0.76 | All potentiate |
| Patterns | Same at `s = 0.03` | flash 0.20; loom 0.05; bar 0.15; dot 0.007; noise 0.19 | Bar and noise fire |

## Numerics [#numerics]

| Run | `h` 0.04 / 0.02 / 0.01 / 0.005 | Note |
|---|---|---|
| Flash train, error vs RK45 | `9.2e-3 / 4.6e-3 / 2.3e-3 / 1.1e-3` | First order; 23 switches at every `h` |
| Continuous input, error vs RK45 | `1.2e-3 / 3.5e-4 / 1.8e-4 / 8.9e-5` | Converges; on-time 26.5 s at every `h` |
| Continuous input, `y` switches | 175 / 346 / 690 / 1378 | **Doubles as `h` halves**: chatter |
| RK45 reference runtime | flash 0.19 s; continuous 97 s | Step control crawls along the threshold |

Weight commit windows (bar train, `s = 0.05`):

| Window (steps) | 1 | 4 | 16 | 64 | 512 |
|---|---|---|---|---|---|
| State error vs window 1 | 0 | 5e-6 | 5e-5 | 1.4e-4 | 9.7e-4 |
| Steps where `y` differs | 0 | 20 | 102 | 157 | 196 |
| Runtime (s) | 0.40 | 0.47 | 0.48 | 0.39 | 0.37 |

## Findings [#findings]

1. **Phase sets the sign of learning.** Identical flashes raise or lower weights depending
   only on when they arrive relative to `p(t)`. With the stimulus period equal to the
   preference period, every default protocol lands at a positive phase and potentiates.
2. **Learning does not depend on firing.** The dot never fires, yet its pixels reach
   `w ≈ 1`. Anti-phase flashes depress weights while firing stays near 20%. Tags see input,
   phase, and `R`, not `y` (as specified).
3. **The hard threshold chatters.** Under sustained input `R` settles where
   `R Σwx = θ`, and `y` toggles every few steps. The state and the time-averaged on-time
   converge, but the switch count grows without limit as `h` shrinks. Switch counts and
   spike-like statistics are not meaningful in this regime.
4. **Small stimuli cannot fire at `s = 0.1`.** `θ = sN` ignores stimulus size; the dot
   (≤ 4 px) is below threshold even at `w = R = 1`.
5. **Competition dilutes per-synapse learning.** Allocation is shared across all tags, so a
   synapse learns ~5× slower when 100 pixels are tagged than when 10 are.
6. **Leftover tags keep acting after input ends.** After continuous input, residual
   negative tags pull `w` from 0.51 to 0.44 during rest (dashboard: *Sustained input*).
7. **Windowed commits do not pay off here.** In v1 `w` affects only `y`, so windows only
   matter near the threshold and gave no speedup.

## Open questions [#open]

| Question | Options |
|---|---|
| Chatter | Accept `y` as a duty fraction; add hysteresis; or solve the sliding mode explicitly (Filippov). Each changes the model. |
| Input-only tagging | Keep; or gate targeting by `y` (Hebbian coincidence) as a v2 candidate |
| Threshold scale | Keep `θ = sN` with `s` per experiment; or scale by stimulus size |
| Defaults | Sweep `η`, `c_w/ρ`, `f` against stimulus period before fixing them |
| Information metric | Define the input ensemble and metric before measuring sparsity or information gain |

Try the cases on the [Dashboard](/archive/dashboards/v3-cell): *Phase-aligned flashes*, *Anti-phase
flashes*, *Contradiction*, *Sustained input*, *Sparse dot*.

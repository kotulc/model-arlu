---
title: Model v2 Baseline
description: "Baseline of the v2 draft: steady input settles exactly at its target, over-activity prunes, unused inputs decay, but brief stimuli cannot reach the target at any drain rate."
date: 2026-12-05
model: v2
tags: [single-unit, baseline, homeostasis, temporal-preference]
---

# Model v2 baseline characterization

> **Archived.** The current model is described under [Models](/models).

First pass over the [model v2](/archive/models/v2) draft: 11 property checks and 15 experiments at
defaults (`ρ = 0.05`, `cₐ = 0.1`, `f = 0.1`, `φ = 0`, `W = 5 s`, `λ = 0.002`). Every check
passes. Steady input settles exactly at `R̄ = 0.5` and the target duty of 25%. Brief stimuli
stay off target at every drain rate tried.

## Setup [#setup]

| Item | Value |
|---|---|
| Model | [v2](/archive/models/v2) draft, 6 intrinsic parameters at defaults |
| Inputs | 10×10 pixels, one synapse each, `N = 100`; threshold 1 |
| Execution | `h = 0.01 s`, `w₀ = 0.5`, all synapses connected, `R = 1`; windows aligned to multiples of `W` |
| Target | `R̄ = 0.5`, i.e. firing `y* = ρ/(2cₐ) = 0.25` of stimulus time |
| Accounting | Window means and firing fractions count stimulus steps only; summaries average the last 10 windows with a stimulus |
| Phase convention | Rhythm positive from 0–5 s and negative from 5–10 s of each period; group A is the top pixel row, group B the second |
| Reproduce | `python -m arlu.checks` and `python -m arlu.experiments` (about 2 minutes) |
| Records | [`results/v2-baseline/`](https://github.com/kotulc/model-arlu/tree/main/results/v2-baseline) |

## Checks [#checks]

All 11 [property checks](/archive/models/v2#validation) pass. Bounds hold for random parameters
(including `λ` up to 10), signed random weights, random masks, N up to 2000, and `h` up to
1 s. Total change per window stays below `|E|` (0.498 at `|E| = 0.5`).

## Results [#results]

| Experiment | Measurement | Result |
|---|---|---|
| Quiescence | No input for 600 s | No firing, no updates; `R = 1` |
| Equilibrium | Continuous input to group A, 1200 s | Firing 0.25, `R̄ = 0.500`, `E = 0`; `w_A` 0.5 → 0.20; unused pixels decay to 0.23 |
| Overdrive | Continuous whole field, 3600 s | Drains `R` to 0.02; weights pruned to 0.02; firing 0.25 at `R̄ = 0.50` from 770 s |
| Window | Same as equilibrium, `W` = 2 / 5 / 10 / 50 s | All settle at `w_A = 0.20`, firing 0.25 |
| Drain | 2 s flashes at the + / − peak, 1200 s, `cₐ` = 0.05 / 0.1 / 0.15 / 0.2 | `R̄` 0.80 / 0.60 / 0.39 / 0.25; fires through every flash; `w` + peak 0.65 / 0.56 / 0.33 / 0.07, − peak 0.06 / 0.33 / 0.32 / 0.06 |
| Phase | Group A pulsed at 8 phases from rest, 300 s | `Δw` +0.12 to +0.24 at phases 0–3, −0.40 at 4–7; `R̄ = 0.90`–0.94 |
| Differentiation | Group A at the + peak, group B at the − peak | A 0.92, B 0.12; `R̄ = 0.85` |
| Decay | Flashes on the top half for 1200 s, then 1200 s rest | Lit 0.60, unlit 0.40; unchanged by rest |
| Patterns | Firing / `R̄` / `w` of lit pixels: flash, loom, bar, dot, noise | 1.0 / 0.60 / 0.36; 1.0 / 0.72 / 0.53; 1.0 / 0.63 / 0.36; 0.80 / 0.68 / 0.72; 1.0 / 0.60 / 0.34 |
| Sparse | 0.5 s whole-field pulses every 10 s, 3600 s | `R̄ = 0.90`, `E = +0.40`; `w` 0.68 at 1200 s, 0.87 at 3600 s |
| Competition | One window at the + peak, 10 / 20 / 50 / 100 px | Per synapse `Δw` 0.013 / 0.008 / 0.004 / 0.002; total 0.15 / 0.19 / 0.22 / 0.22 |
| Random start | `w₀ ∈ [−1, 1]`, half connected: continuous A / noise / A+B | `R̄` 0.66 / 0.64 / 0.85: all under-active after 1200 s |
| Threshold | Lowest `R` that fires at `w = 0.5`: flash, loom, bar, noise, dot | 0.02 / 0.02 / 0.10 / 0.07 / 0.50 |

## Numerics [#numerics]

| Run | `h` 0.04 / 0.02 / 0.01 / 0.005 | Note |
|---|---|---|
| Group A / B pulses, 30 s, error vs RK45 | `6.1e-3 / 7.8e-5 / 3.9e-5 / 2.0e-5` | First order below 0.04 (where 0.5 s pulses misalign with the step) |
| RK45 on steady input | Minutes per simulated second | At equilibrium `y` toggles on the threshold; the step-size control crawls, so the reference uses pulses |

## Findings [#findings]

1. **Steady input regulates exactly.** Continuous input settles at `R̄ = 0.5` and firing
   `y* = 25%` for every window length tested. Whole-field overdrive drains `R` to 0.02
   (`1/Σwx`), prunes, and settles from 770 s.
2. **Brief stimuli cannot reach the target.** Within a 2 s flash the cell fires throughout or
   not at all, so `R̄` is set by `cₐ`, flash length, and recovery rather than by weights. The
   drain sweep crosses 0.5 between `cₐ` = 0.1 and 0.15 without stopping there.
3. **Near the target, the rhythm differentiates.** At `cₐ = 0.1` (`R̄ = 0.60`) the + peak
   grows to 0.56 and the − peak falls to 0.33; at `cₐ` 0.05 and 0.2 both land together.
4. **The firing term makes phase matter at rest.** With `y* − y < 0` while firing, it offsets
   the positive bias of a rested cell: pulses at the negative phase prune (−0.40) even at
   `R̄ = 0.93`. Phase signs every pulse protocol tested.
5. **Unused inputs decay, only under stimulus.** Unlit pixels fall to 0.40 during 1200 s of
   flashes and do not change at rest. Pixels used part of the time also decay (dot, noise).
6. **The window is the learning rate.** Each window spends at most `|E|`, split across tags,
   so wide stimuli learn slowly per synapse (0.002 per window at 100 px).
7. **Sparse and random starts stay under-active.** 0.5 s pulses keep `R̄` at 0.90 and
   weights climb toward 1; random signed starts are still under target after 1200 s.

## Open questions [#open]

| Question | Options |
|---|---|
| Brief stimuli | Accept protocol-dependent targets; draw `cₐ` per cell; or measure activity differently for short stimuli |
| Learning speed | Integrate `E` across windows (2–10× faster in sketches, but overshoots) |
| Partly used inputs | Scale decay by how often an input is used, or accept slower growth for moving stimuli |
| Short-term suppression | `R²` in the drive suppresses faster but slows learning ([design log](/archive/models/v2/design-log#iteration)) |

Try the cases on the [Dashboard](/archive/dashboards/v3-cell): *Sustained input*, *Phase-aligned flashes*,
*Anti-phase flashes*, *Sparse dot*.

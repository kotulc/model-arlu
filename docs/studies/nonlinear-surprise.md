---
title: Estimator Cells - Nonlinearity and Calibrated Surprise
description: "Which nonlinearity lets local estimator cells learn action-conditioned dynamics, and how it fits recurrent pools: dendritic branches win (R² 0.93, above an action-gated oracle). And a replacement for the resource R: surprise as a z-score against the error spread calibrated during learning cuts false alarms about 8× while keeping detection."
date: 2026-12-10
model: v3
tags: [population, benchmark, noise]
---

# Estimator cells: nonlinearity and calibrated surprise

Follow-up to the [world benchmark](/studies/world-benchmark), with `R` and hysteresis dropped
from the [estimator cell](/models/candidates/estimator).

## Summary [#summary]

| Question | Answer |
|---|---|
| Best nonlinearity | **Dendritic branches**: z = b + Σₖ relu(wₖ·x), each branch learning by the cell's error while active. Action task R² 0.93 with 16 branches, above the action-gated oracle (0.84); shift 0.87, above the linear ceiling (0.79) |
| Random hidden pools (fixed) | Help (action 0.67–0.79) but need many units and stay below dendrites |
| Experts chosen by last frame's surprise | Fail (0.13–0.51): per-cell selection on single-frame errors is too noisy |
| Recurrence | Neighbour estimates in place of the previous frame: linear 0.56, dendrites 0.66. Settling 3 times within a frame adds ≈ 0.01. Recurrent dendrites diverge transiently in training |
| Replacement for `R` | Surprise as a z-score, \|e\| ≥ θ√(v + ε), with v the squared error averaged **only while learning**. θ 2: false alarms 2% instead of 17% at σ 0.1, novel-speed AUC 0.98 |
| Error spread averaged always | Fails like `R`: it adapts to sustained novelty (AUC ≈ 0.5) |

## 1. Nonlinearity [#nonlinearity]

Same world and noise as the benchmark (σ 0.1 in training); held-out R² against the clean next
frame, learning off, 3 seeds.

| Unit | Action, σ 0 / 0.1 | Shift, σ 0 / 0.1 | Learns |
|---|---|---|---|
| linear | 0.54 / 0.50 | 0.86 / 0.78 | yes |
| gated (oracle: pool per action) | 0.92 / 0.84 | — | yes |
| relu 16 / 64 (fixed hidden pool) | 0.73 / 0.67, 0.83 / 0.78 | 0.87 / 0.80, 0.89 / 0.84 | readout only |
| binary 64 (fixed, thresholded) | 0.84 / 0.77 | 0.87 / 0.81 | readout only |
| **dendrites 4 / 16** | 0.89 / 0.87, **0.97 / 0.93** | 0.91 / 0.87, **0.91 / 0.87** | yes |
| experts 3 / 6 | 0.46 / 0.13, 0.39 / 0.15 | 0.62 / 0.51, 0.37 / 0.32 | winner only |

Dendritic cell rule (normalized LMS through the active branches; `P_e` counts active branches):

```math
z = b + \sum_k \mathrm{relu}(w_k\cdot x),\qquad
\dot w_k = g\,e\,x\,[w_k\cdot x>0],\qquad \dot b = g\,e,\qquad
g=\frac{\eta}{\varepsilon+\max(q,\ \|x\|^2 P_e + 1)}
```

- The nonlinearity sits inside the cell, so every cell stays a local learner: no hidden layer
  needs credit from elsewhere.
- Dendrites also beat the oracle on clean input: piecewise-linear maps fit the bump edges and
  the clipping at 1 that linear pools cannot.
- Fixed random pools need learning gated off per population, which the design allows, but
  give less per unit than learned branches.

## 2. Recurrence [#recurrence]

Shift task, neighbour estimates as input instead of the previous frame (R² at σ 0 / 0.1):

| Unit | Previous frame as input | Last frame's estimates | Settle 3 within frame |
|---|---|---|---|
| linear | 0.86 / 0.78 | 0.63 / 0.56 | 0.64 / 0.57 |
| relu 64 | 0.89 / 0.84 | 0.67 / 0.63 | 0.69 / 0.63 |
| dendrites 16 | 0.91 / 0.87 | 0.73 / 0.66 | 0.74 / 0.66 |

- Settling adds little here: each patch already holds everything a one-step prediction needs.
  It should matter for interactions wider than a patch, or multi-step rollouts.
- Recurrent dendrites diverged early in training (training R² far below 0) before recovering:
  unbounded estimates fed back through rectified branches. Communicated estimates need a
  bound, e.g. clipped to the target range.

## 3. Calibrated surprise [#surprise]

Population firing per frame; AUC of novel against familiar segments, training noise varied
0–0.3. Fixed threshold 0.25 against z-scores with the error spread `v` averaged only while
learning (rate ρ 0.05; ρ 0.005 within 0.03):

| Threshold | Familiar firing σ 0 / 0.1 / 0.3 | Novel speed | Wider | Noise 0.5 |
|---|---|---|---|---|
| Shift: fixed 0.25 | 0.10 / 0.17 / 0.53 | 0.96 | 0.82 | 1.00 |
| Shift: z-score 1.5 | 0.04 / 0.06 / 0.35 | 0.98 | 0.78 | 1.00 |
| **Shift: z-score 2** | 0.01 / 0.02 / 0.22 | **0.98** | 0.71 | 1.00 |
| Shift: z-score 3 | 0.00 / 0.00 / 0.08 | 0.86 | 0.58 | 1.00 |
| Action (gated): fixed 0.25 | 0.04 / 0.07 / 0.47 | 0.73 | 0.89 | 1.00 |
| Action (gated): z-score 1.5 | 0.03 / 0.04 / 0.35 | 0.78 | 0.89 | 1.00 |

- Each cell calibrates its own uncertainty while it learns; frozen, it flags errors beyond
  that calibration. Noise above the training level still counts as surprise, by design.
- Averaging the error spread during tests too (as `R` did with firing) adapts the detector to
  the novelty itself: novel-speed AUC 0.37–0.82, below the fixed threshold.

## Proposal: dendritic estimators in recurrent pools [#proposal]

| Level | Design |
|---|---|
| Cell | Estimator with K dendritic branches (one new parameter, K); output `z`; surprise against its calibrated error spread |
| Pool | Cells sharing an input neighbourhood (a connectivity mask), each with its own target, a state variable; learning gated per pool |
| Within a frame | Pools exchange estimates (bounded to the target range) and iterate a few settling steps, not tied to frames |
| Across frames | Pools exchange surprise one frame late, once targets are known; surprise can weight a neighbour's estimate (confidence) or gate learning |
| Prediction | The settled estimates of the output pool; rollouts feed predictions back as input |

| Next test | Question |
|---|---|
| Bounded recurrence | Does clipping communicated estimates remove the divergence? |
| Wider interactions | A world where the next pixel depends on more than the patch (e.g. collisions): does settling then pay? |
| Surprise as confidence | Do neighbours weighting estimates by surprise beat plain recurrence? |
| Surprise-gated learning | Learning only when surprised: fewer updates, more noise-robust? |

Adopted 2026-12-11: the calibrated z-score (θ 2) is the estimator cell's only surprise threshold.

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Nonlinearity, recurrence | `python scripts/nonlinear.py` | `results/estimator/nonlinear.json` |
| Surprise | `python scripts/world.py 10 surprise`, with the fixed and scaled variants since removed | `results/estimator/surprise.json` (calibrated), `surprise-adapting.json` (spread averaged always) |

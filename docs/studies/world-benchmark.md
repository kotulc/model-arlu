---
title: World Benchmark - Estimator Cells Predicting a Pixel World
description: "First benchmark of the new direction: a population of estimator cells predicts the next frame of a noisy 1-D pixel world and fires on surprise. Near the linear ceiling on autonomous dynamics, action-gated pools for action-conditioned dynamics, strong out-of-distribution detection. The resource R and hysteresis add nothing to learning."
date: 2026-12-10
model: v3
tags: [population, control, benchmark, noise]
---

# World benchmark: estimator cells predicting a pixel world

First study under the [new direction](/models/candidates#vision): each [estimator
cell](/models/candidates/estimator) predicts one pixel's next value; the population predicts
the frame.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can cells learn a world's dynamics online? | Yes: R² 0.78 at noise σ 0.1, against 0.79 for batch ridge on the same inputs |
| Action-conditioned dynamics? | Not with the action as input (0.50): the map is a conjunction of action and position. One pool per action, gated from outside, reaches 0.83 |
| Does surprise detect novelty? | Novel speed: AUC 0.94 (0.99 without `R`); noise burst ≈ 1.0; wider objects 0.6–0.8 |
| Does noise in training help? | Varied σ (0–0.3) trades clean accuracy (0.86 → 0.79) for heavy-noise accuracy (0.12 → 0.31) |
| Do `R` and hysteresis help learning? | No: identical R² to three decimals. `R` only adapts firing, cutting false alarms under heavy noise and lowering AUC |
| Neighbour estimates as recurrence? | Works (0.56) but trails the previous frame as input (0.78) |

## Setup [#setup]

| Item | Setting |
|---|---|
| World | Ring of 32 pixels in [0, 1]; bumps (0.5, 1, 0.5) |
| shift | 3 bumps at ±1 pixel per frame; each flips direction with probability 0.02 per frame. Linear in two frames |
| action | 1 bump moved by an action in `{−1, 0, +1}`, changing with probability 0.3 per frame |
| echo | A driver bump at ±1 per frame, flipping with probability 0.2; an echo half a ring away follows one frame late (long-range structure; added 2026-12-11, [study](/studies/heterogeneous#echo)) |
| Noise | Observations = frame + Gaussian noise, zero mean, σ per 200-frame block: fixed 0.1, or uniform in [0, 0.3]. Not clipped |
| Target | The next noisy observation; scores use the clean next frame |
| Cell input | Patch of radius 2 (5 pixels), plus by wiring: previous frame's patch (local); neighbours' last estimates (recurrent); action one-hot (single); none, one pool per action (gated) |
| Run | 20,000 training frames (0.1 s each, one step); tests frozen, 2000 frames each; 3 seeds |
| Variants | full; no `R` (γ 0); no hysteresis; plain (both 0) |

## 1. Prediction [#prediction]

R² against the clean next frame, learning off, by test noise σ (full model; other variants
within 0.001):

| Task, wiring | Training noise | σ 0 | σ 0.1 | σ 0.3 | Ridge, σ 0.1 |
|---|---|---|---|---|---|
| shift, local | fixed 0.1 | 0.86 | 0.78 | 0.12 | 0.79 |
| shift, local | varied 0–0.3 | 0.79 | 0.74 | 0.31 | 0.76 |
| shift, recurrent | fixed / varied | 0.63 / 0.59 | 0.56 / 0.55 | 0.04 / 0.21 | — |
| action, single pool | fixed / varied | 0.54 / 0.43 | 0.50 / 0.40 | 0.17 / 0.20 | — |
| action, gated pools | fixed / varied | **0.91 / 0.77** | **0.83 / 0.72** | 0.17 / 0.31 | — |

- Online learning reaches the batch ceiling; the remaining error is direction flips, which
  no predictor can foresee, and input noise.
- Noise in training acts as regularization: shrunk weights, worse on clean input, better
  under heavy noise.
- A network of linear estimators stays linear. The action task needs the action to select
  the map, here by gating which pool estimates and learns.

## 2. Surprise [#surprise]

Population firing per frame, AUC of novel segments against familiar ones (σ 0.1):

| Task, wiring | Novel speed (2 px) | Wider objects | Noise σ 0.5 | Familiar firing σ 0 / 0.1 / 0.3 |
|---|---|---|---|---|
| shift, local, full | 0.94 | 0.62 | 0.99 | 0.05 / 0.09 / 0.26 |
| shift, local, no `R` | **0.99** | **0.76** | 1.00 | 0.06 / 0.16 / 0.61 |
| action, gated, full | 0.72 | 0.70 | 1.00 | 0.02 / 0.05 / 0.24 |
| action, gated, no `R` | 0.81 | 0.81 | 1.00 | 0.02 / 0.06 / 0.53 |

- `R` adapts surprise: sustained novelty fades from the signal, which lowers AUC over a
  2000-frame novel segment.
- Without `R`, heavy noise saturates the detector (0.61 of cells firing at σ 0.3): the
  threshold does not scale with the noise. An error-variance-normalized threshold would do
  what `R` approximates, without its cost.
- Hysteresis changes firing by under 0.01.

## 3. Relearning [#relearning]

With learning on, the shift world switches to speed 2: R² over 200-frame bins rises 0.15 →
0.73 (local) and 0.27 → 0.48 (recurrent) within 2000 frames, the same for every variant.
Surprise falls with it (0.14 → 0.10 full, 0.40 → 0.20 no `R`).

## Decisions [#decisions]

| Question | Recommendation |
|---|---|
| Resource `R` | Drop: no learning role (its gain fade cancels under normalization unless `R` is below 0.1), and it lowers detection. If noise-robust surprise is needed, normalize the error by a running error variance instead |
| Hysteresis | Drop: no measurable effect |
| Nonlinearity | Open: gated pools work for discrete actions; general dynamics will need a nonlinearity somewhere in the population |
| Recurrence | Next: pools that iterate within a frame, and surprise passed between neighbours (delayed one frame, so no cell sees the target early) |

Adopted 2026-12-10: `R` and hysteresis dropped. Follow-up: [nonlinearity and
surprise](/studies/nonlinear-surprise).

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Benchmark | `python scripts/world.py` on the cell with `R` and hysteresis (since removed) | `results/estimator/world.json` |

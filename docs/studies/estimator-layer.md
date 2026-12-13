---
title: Estimator Layer - Branches, Signs, Weight Sharing, and Cost at Scale
description: "The estimator cell as a batched torch layer with K dendritic branches, signed or positive branch sums, and shared (convolutional) or per-cell weights. K 4-8 gives most of the gain; shared weights match per-cell accuracy at 1/P the memory and up to 3.6x the speed; recurrence stays stable without a bound. 262k cells step in 3-10 ms on the GPU."
date: 2026-12-11
model: v3
tags: [population, benchmark, scaling]
---

# Estimator layer: branches, signs, weight sharing, and cost at scale

The [estimator cell](/models/candidates/estimator) as a population layer (`arlu/layer.py`),
on the [world benchmark](/studies/world-benchmark). Follows [nonlinearity and
surprise](/studies/nonlinear-surprise).

## Summary [#summary]

| Question | Answer |
|---|---|
| How many branches? | K 4 captures most of the gain; K 8 a little more. Action R² 0.50 (K 1) → 0.80–0.88 (K 4) → 0.89–0.92 (K 8) |
| Signed or positive sums? | Mixed. Signed fits clean input better (shift, σ 0: 0.92 vs 0.84 at K 8) and is equal at K ≥ 4 on action, but K 2 signed is poor (one positive, one negative branch) |
| Shared (convolutional) weights? | Same or better accuracy at K ≥ 4, 1/P the memory, and 2.5–3.6× faster on the CPU at scale. Learning per frame is no faster here, because every position sees the same statistics |
| Recurrence? | Stable without a bound in every run. Branches and sharing help (0.55 → 0.66). The bound gained nothing and one bounded seed failed (0.23) |
| Surprise | False alarms 1–6% at the training noise. Detection improves with the model: novel speed AUC 0.996 on shift; 0.68 (K 1) → 0.83–0.85 (K 4–8) on action |
| Cost | GPU: about 0.4 ms per step up to 16k cells (launch overhead), 3–10 ms at 262k cells. K 16 costs 2–3.6× K 1 on the GPU, not 16× |

## Layer [#layer]

| Item | Form |
|---|---|
| Estimate | u = W x per branch; z = b + Σₖ sₖ relu(uₖ) (K 1: z = b + w·x) |
| Signs sₖ | Fixed: alternating +1, −1 (signed), or all +1 |
| Learning | Normalized LMS through the active branches, gated from outside; shared weights take the mean of the cells' updates |
| Layouts | Shared weights on patches (a convolution); per-cell weights on patches (locally connected); per-cell weights on one input, optionally masked (fully connected) |
| Operations | One einsum forward, one masked outer-product update; batch dimension for parallel copies |

K 1 with per-cell weights matches `arlu/estimator.py` exactly (500 steps, max weight
difference 1e-16).

## 1. Accuracy [#accuracy]

R² against the clean next frame, frozen, training noise σ 0.1 (3 seeds):

| K, layout, sums | Shift σ 0 / 0.1 | Action σ 0 / 0.1 |
|---|---|---|
| 1, per cell | 0.86 / 0.78 | 0.54 / 0.50 |
| 1, shared | 0.87 / 0.79 | 0.63 / 0.56 |
| 2, per cell, positive / signed | 0.88 / 0.83, 0.89 / 0.83 | 0.74 / 0.70, 0.64 / 0.61 |
| 2, shared, positive / signed | 0.89 / 0.84, 0.90 / 0.84 | 0.65 / 0.63, 0.46 / 0.44 |
| 4, per cell, positive / signed | 0.87 / 0.84, 0.90 / 0.85 | 0.91 / 0.87, 0.90 / 0.85 |
| 4, shared, positive / signed | 0.87 / 0.84, **0.91 / 0.86** | 0.85 / 0.80, **0.92 / 0.88** |
| 8, per cell, positive / signed | 0.84 / 0.85, 0.91 / 0.86 | 0.94 / 0.91, 0.94 / 0.90 |
| 8, shared, positive / signed | 0.84 / 0.86, **0.92 / 0.87** | **0.96 / 0.92**, 0.95 / 0.89 |

- Linear cells (K 1) cannot do the action task in any layout.
- Positive-only branches form convex functions and lose some clean-input accuracy on shift.

## 2. Recurrence [#recurrence]

Shift with neighbours' last estimates in place of the previous frame (signed branches),
R² at σ 0.1:

| K | Per cell | Per cell, bounded | Shared | Shared, bounded |
|---|---|---|---|---|
| 1 | 0.55 | 0.55 | 0.57 | 0.58 |
| 4 | 0.60 | 0.60 | 0.64 | 0.51 (one seed 0.23) |
| 8 | 0.64 | 0.64 | **0.66** | 0.66 |

- The divergence seen with positive branches ([earlier](/studies/nonlinear-surprise#recurrence))
  does not occur with signed branches.
- A shared layer has one set of weights, so one bad start affects every cell.

## 3. Cost at scale [#cost]

Seconds per learning step, 10 inputs per cell, batch 1, float32. CPU: 10 threads. GPU: AMD
RX 9060 XT, ROCm, no kernel fusion.

| Cells | K | CPU per cell / shared | GPU per cell / shared |
|---|---|---|---|
| 1,024 | 1 / 4 / 16 | 0.15 / 0.28 / 0.25 ms, 0.14 / 0.21 / 0.38 ms | 0.4–0.6 ms (overhead) |
| 16,384 | 1 / 4 / 16 | 1.3 / 2.3 / 3.2 ms, 1.0 / 0.9 / 1.3 ms | 0.4–0.6 ms |
| 262,144 | 1 | 4.6 ms, 4.0 ms | 2.9 ms, 3.0 ms |
| 262,144 | 4 | 17 ms, 7.1 ms | 6.5 ms, 5.7 ms |
| 262,144 | 16 | 54 ms, 15 ms | 10.4 ms, 6.5 ms |

- Shared weights compute one update for the whole layer instead of one per cell.
- Below about 16k cells the GPU is bound by kernel launches (about 15 per step); fusing them
  (WSL2 ROCm with `torch.compile`) or batching parallel copies would cut that.
- Recurrent settling multiplies these costs by the number of settling steps.

## 4. Bounded estimate (tanh squash) [#squash]

Estimate squashed into the target range [0, 1] plus a margin m each side:
z = c + r tanh((d − c) / r), d the branch sum, c 0.5, r 0.5 (1 + m). Slope 1 at the centre;
the update ignores the slope, so saturated cells keep learning. Shared, signed; 3 seeds; test
R² at σ 0.1 (σ 0 in brackets).

| Task, K | Unbounded | m 0.1 | m 0.25 |
|---|---|---|---|
| Shift, K 1 | 0.78–0.79 (0.86–0.87) | 0.85–0.86 (0.90–0.91) | 0.84–0.85 (0.90–0.91) |
| Shift, K 4 | 0.84–0.87 (0.90–0.92) | 0.87–0.89 (0.92–0.93) | 0.86–0.89 (0.92–0.93) |
| Shift recurrent, K 4 | 0.61–0.66 (0.68–0.73) | 0.61–0.66 (0.71–0.74) | 0.62–0.67 (0.71–0.74) |
| Action, K 1 | 0.55–0.57 (0.62–0.63) | 0.59–0.61 (0.63–0.64) | 0.59–0.61 (0.63–0.64) |
| Action, K 4 | 0.85–0.90 (0.89–0.94) | **0.92–0.95 (0.95–0.98)** | 0.89–0.93 (0.93–0.96) |

- Better or equal everywhere; m 0.1 is best or tied. False alarms (1–6%) and novelty AUC
  unchanged.
- K 1 becomes nonlinear (a bounded linear cell) and gains most on shift (+0.07).
- Recurrence: no change in accuracy; the communicated estimate is now bounded by construction.

## Recommendations [#recommendations]

| Decision | Recommendation |
|---|---|
| Branches | Adopt; default K 4 (K 8 where accuracy matters more than cost) |
| Signs | Signed (alternating), with K ≥ 4 |
| Layout | Shared weights for spatial pools; per-cell or fully connected where positions differ or inputs are not spatial |
| Recurrence bound | Not needed with signed branches |
| Output bound | tanh squash to the target range, margin 0.1 (adopted 2026-12-11; layer default) |

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Comparison | `python scripts/layer_bench.py` | `results/estimator/layer.json` |
| Squash | `python scripts/layer_bench.py squash` | `layer-squash.json` |
| CPU timing | `python scripts/layer_bench.py time cpu` | `layer-time-cpu.json` |
| GPU timing | ROCm environment: `python scripts/layer_bench.py time cuda` | `layer-time-cuda.json` |

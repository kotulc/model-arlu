---
title: Useful Depth - Layers That Set Each Other's Targets
description: "Hidden estimator cells become useful when the layer above sends down the input it wished for. On a task needing pixels out of one layer's reach, three layers score R² 0.96 (untrained hidden layers 0.93, one layer -0.29); with 4 channels 0.85 vs 0.54. An encoder-decoder chain trained on reconstruction does worse than untrained layers. Backprop with Adam is still better and faster: 0.99."
date: 2026-12-11
model: v3
tags: [population, depth, learning-rule]
---

# Useful depth: layers that set each other's targets

Earlier hidden pools added little ([configurations](/studies/pool-configs)): each learned its own
target, and nothing made it useful to the next. Here the layer above sets the target. Script:
`scripts/depth.py`; 5 seeds.

## Summary [#summary]

| Question | Answer |
|---|---|
| Does depth pay? | Yes, when readers set the targets (**wish**): better than untrained hidden layers in 29 of 30 runs |
| Where most? | Narrow layers, where random features can't do the work: far task, 4 channels, 0.54 → 0.85 |
| Encoder-decoder chain (reconstruction)? | No: below untrained layers in 28 of 30 runs; adding it to wish hurts too |
| Every layer estimating the final target? | Unreliable: 0.60–0.88 |
| Against backprop? | Adam reaches 0.98–1.00 and is there within about 3,000 frames. The gap is largest with narrow layers |
| Is it a new rule? | No: wishes follow the same direction as backprop (cosine 1.0 for one layer), with normalized LMS steps. What is new is that hidden cells stay ordinary estimators |

## Rule [#rule]

A cell's error fixes its weights; the same error, with input and weights swapped, says what its
inputs should have been:

```math
\Delta w \propto \frac{e\,x}{\|x\|^2+1},\qquad
\Delta x \propto \frac{e\,w}{\|w\|^2+1}
```

A hidden cell's target is its estimate plus the sum of its readers' wishes, times the slope of
its bound.

| Detail | Why |
|---|---|
| Slope of the bound | Without it, requests push cells past their bound without end: 0.96 → −0.27 |
| Plain averaging in hidden layers, surprise pooling on top | A hidden cell's error is a request, not a misprediction; weighting it by surprise made learning diverge |
| Hidden range [−1, 1] | With surprise pooling on top, centred inputs learn faster on the far task (untrained layers 0.70 → 0.86) |

## Tasks [#tasks]

One bump on a ring of 32 pixels, moved by an action (−1, 0, +1); cells read a patch of radius 2
and the action. **near**: speed 1. **far**: speed 4, so the needed pixel is out of one layer's
reach.

## Results [#results]

R² on clean next frames after 20,000 frames, mean (lowest seed); columns are layers × channels:

| Hidden targets | near 2 × 4 | near 2 × 12 | far 3 × 4 | far 3 × 12 | far 5 × 4 | far 5 × 12 |
|---|---|---|---|---|---|---|
| Untrained | 0.85 (0.82) | 0.95 (0.95) | 0.54 (0.44) | 0.93 (0.91) | 0.45 (0.29) | 0.86 (0.82) |
| **wish** | **0.94 (0.93)** | **0.96 (0.96)** | **0.85 (0.59)** | **0.96 (0.95)** | **0.81 (0.57)** | **0.96 (0.96)** |
| wish, surprised cells only | 0.94 | 0.96 | 0.66 | 0.94 | 0.70 | 0.92 |
| wish, fixed random weights | 0.74 | 0.95 | −0.10 | 0.86 | 0.24 | 0.71 |
| encode (reconstruction) | 0.73 | 0.92 | 0.19 | 0.80 | 0.13 | 0.79 |
| encode + wish | 0.87 | 0.95 | 0.42 | 0.85 | 0.52 | 0.89 |
| refine (final target) | 0.84 | 0.88 | 0.71 | 0.83 | 0.60 | 0.88 |
| Backprop, Adam | 0.98 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 |

| One layer | near | far |
|---|---|---|
| One pool | 0.58 | −0.29 |
| One pool per action | 0.96 | 0.08 |

Routing solves the near task as well as a second layer does; only depth solves the far one.

## Limits [#limits]

- The hidden learning rate (η 3) was chosen on wish with 2 of the seeds. In short trials at lower rates
  (0.3, 1) encode still did not beat untrained layers.
- Narrow stacks are seed-dependent (lowest 0.57–0.59).
- Small tasks, one moving object. Reconstruction may pay where data without a task are plentiful
  or the code must compress; neither was tested.
- Depth and competition between pools are not combined yet.

## Reproduce [#reproduce]

`python scripts/depth.py` → `results/estimator/depth.json` (13 minutes, 10 workers)

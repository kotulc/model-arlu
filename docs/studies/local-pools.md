---
title: Local Specialization - Pools That Organize Around Simultaneous Dynamics
description: "Two estimator pools with identical rules and no labels split two opposite local motions present at the same time. Plain local competition works in 3 of 10 seeds and collapses to one pool in most others; scaling a pool's error by its lifetime share of wins makes all 10 specialize (R² 0.85 vs 0.50 for one pool of equal compute, 0.93 with true labels). Cells where objects meet get worse."
date: 2026-12-11
model: v3
tags: [population, self-organization, routing]
---

# Local specialization: pools that organize around simultaneous dynamics

[Recruitment](/studies/recruit-pools) found one specialist per dynamic, but one dynamic governed
the whole frame. Here both are present at once, in different places. Script:
`scripts/local_pools.py`; 10 seeds.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can pools specialize locally without labels? | Yes, with fair competition: 10 of 10 seeds, right role at 95% of cells |
| What fails without it? | One pool wins everything early; about 3 of 10 seeds specialize when motion is hidden |
| Is it worth it? | Motion hidden: R² 0.85, against 0.50 for one pool of equal compute. Motion visible (previous frame read): no gain (0.87 vs 0.90) |
| Are roles kept? | Yes: 95–96% after 5000 frames without leftward motion, while learning. Accuracy there still falls (0.88 → 0.45 hidden, 0.89 → 0.68 visible) |
| Likelihood-weighted soft routing? | No: collapses as often as plain error |
| Weak point | Cells where opposite bumps meet: −0.39, against 0.10 for one pool. One winner per cell can't combine two objects |

## Rules [#rules]

| Rule | Who learns and predicts at a cell |
|---|---|
| single | One pool with 8 branches (others: 2 pools of 4) |
| label | The pool of the nearest bump's true direction |
| error | The pool with the least recent squared error in the cell's patch |
| fair | The same, but for learning its error is multiplied by its lifetime share of wins |
| shuffled | fair, with the evidence read half a ring away |
| likelihood | Softmax of recent `e² / v + log v` |

Predictions use evidence up to the last frame only. Ring of 32 pixels, 2 bumps moving ±1 with
2% flips, noise σ 0.1, 15,000 training frames.

## Results [#results]

R² on clean next frames, mean (lowest seed):

| Rule | Motion hidden | Role | Motion visible | Role |
|---|---|---|---|---|
| single | 0.50 (0.47) | — | 0.90 (0.89) | — |
| shuffled | 0.52 (0.50) | 0.62 | 0.89 (0.87) | 0.57 |
| likelihood | 0.56 (0.48) | 0.62 | 0.89 (0.88) | 0.54 |
| error | 0.60 (0.47) | 0.67 | 0.88 (0.86) | 0.74 |
| **fair** | **0.85 (0.84)** | **0.95** | 0.87 (0.86) | 0.95 |
| label | 0.93 (0.91) | 1.00 | 0.94 (0.93) | 1.00 |

Role 0.5 is chance. After the absence phase, with motion visible: fair 0.81, single 0.71, label
0.85.

Cost: every read is local. From 2048 to 8192 pixels the time per pixel stays at about 2.5 µs
(CPU, one thread); below that, call overhead dominates.

## Limits [#limits]

- Two pools for two dynamics; more pools than dynamics is untested.
- One world, one field size for accuracy.
- Not yet used in the [agent](/models/candidates/agent).

## Reproduce [#reproduce]

| Part | Command | Output |
|---|---|---|
| Rules | `python scripts/local_pools.py` | `results/estimator/local-pools.json` |
| Cost | `python scripts/local_pools.py cost` | `local-pools-cost.json` |

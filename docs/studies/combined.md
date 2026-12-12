---
title: Competition and Depth Together - A Network From One Cell
description: "Objects whose motion is hidden and reaches past one layer need both mechanisms: competing pools (which motion?) and depth (how far?). Alone each fails (R² -0.52 and 0.33 on the far task); together 0.70, with no labels; with true labels 0.87. The same deep network trained by backprop without competition scores 0.21. Pools can share their hidden layers."
date: 2026-12-11
model: v3
tags: [population, self-organization, depth, routing]
---

# Competition and depth together: a network from one cell

Combines the [minimal template](/studies/template) with [useful depth](/studies/depth). Code:
`arlu/stack.py` (layers), `arlu/routed.py` (`Contest`); script: `scripts/combined.py`, 5 seeds.

## Summary [#summary]

| Question | Answer |
|---|---|
| Is either mechanism enough alone? | Not when the motion is hidden and out of one layer's reach |
| Together? | R² 0.70 (far) and 0.74 (four motions, near and far), without labels; every seed works (lowest 0.61) |
| Could a better optimizer replace competition? | No: the same stack trained with Adam scores 0.21 and −0.09. One network can't tell hidden motions apart from one frame |
| Does every pool need its own layers? | No: competing only at the top, over shared hidden layers, does as well as whole stacks, at about half the run time |
| What is left? | Far: 0.70 against 0.87 with true labels. Cells where bumps of different speeds meet stay near 0 |

## World [#world]

Ring of 64 pixels, two bumps, each with its own speed, redrawn 2% of frames; noise σ 0.1; 30,000
training frames. Cells read one frame, radius 2.

| Task | Speeds | Needs |
|---|---|---|
| near | ±1 | Pools |
| far | ±4 | Pools and depth (three layers) |
| mix | ±1, ±4 | Four pools and depth |

## Results [#results]

R² on clean next frames, mean (lowest seed); role: share of single-bump cells won by the pool that
serves that motion.

| Network | near | far | mix | Role (far) |
|---|---|---|---|---|
| One layer | 0.37 (0.27) | −0.53 (−0.70) | −0.37 (−0.66) | — |
| Pools, one layer | **0.90 (0.89)** | −0.52 (−0.72) | −0.11 (−0.54) | 0.56 |
| One stack | 0.40 (0.30) | 0.33 (0.24) | −0.50 (−0.56) | — |
| One stack, Adam | 0.32 (0.17) | 0.21 (0.02) | −0.09 (−0.43) | — |
| **Shared layers, top competes** | 0.89 (0.89) | **0.70 (0.61)** | **0.74 (0.71)** | 0.91 |
| Stacks compete | 0.89 (0.88) | **0.71 (0.59)** | **0.74 (0.70)** | 0.92 |
| Stacks compete, same total size | 0.90 (0.89) | 0.69 (0.56) | 0.74 (0.69) | 0.93 |
| Shared layers, true labels | 0.94 (0.94) | 0.87 (0.85) | 0.70 (0.66) | 1.00 |

Labels mark every cell a bump could reach at any of the speeds. On mix those areas are large and
overlap, which likely holds the labelled reference back.

## Design [#design]

| Choice | Form |
|---|---|
| Layers | Three; 12 hidden channels; every cell a bounded linear estimator |
| Competition | Per cell, by recent error within the network's reach; fair share of wins when learning |
| Requests | Only the winning pool's errors are sent down to the shared layers |
| Pools | One per motion; spare pools were tested only in [one layer](/studies/template) |

## Limits [#limits]

- One kind of world, one-dimensional, two objects.
- The number of pools matched the number of motions.
- The [agent](/models/candidates/agent) uses competition ([study](/studies/catch)), not yet depth.

## Reproduce [#reproduce]

`python scripts/combined.py` → `results/estimator/combined.json`

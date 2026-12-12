---
title: Minimal Template - Single-Branch Cells Under Fair Local Competition
description: "Pools of bounded linear cells that compete locally do as well as four-branch cells (R² within 0.02 in 15 of 16 settings), tolerate more pools than dynamics without recruiting or pruning, and split four simultaneous dynamics. An estimator layer reading all pools blends them better than picking a winner, but cells where objects meet stay poorly predicted."
date: 2026-12-11
model: v3
tags: [population, self-organization, routing, ablation]
---

# Minimal template: single-branch cells under fair local competition

Follows [local specialization](/studies/local-pools). Template: a bounded linear
[estimator](/models/candidates/estimator) (K 1), copied into pools that compete for cells
(`arlu/routed.py`). Script: `scripts/template.py`; 6 seeds.

## Summary [#summary]

| Question | Answer |
|---|---|
| Are branches needed once pools compete? | No: K 1 and K 4 are within 0.02 R² in 15 of 16 settings; once K 1 is 0.05 lower (one weak seed) |
| More pools than dynamics? | Fine. 8 pools for 4 dynamics: 4–5 used, same accuracy as 4. 8 pools for 2 dynamics: 2–4 used |
| More dynamics? | 4 speeds at once: R² 0.75 against 0.30 for one pool; right pool at 91% of cells |
| Too few pools? | Degrades smoothly: 2 pools for 4 dynamics 0.64 |
| Do only "active" cells have to compete? | It helps when pools are scarce (4 for 4: 0.75 vs 0.66); with 8 pools it isn't needed (0.75 vs 0.76) |
| Blend instead of picking a winner? | An estimator layer on top is equal or better in most settings (4 for 4: 0.79 vs 0.75); soft weights are about equal to the winner |

## World [#world]

Ring of 32 pixels, 2 bumps, each with its own speed (±1, or ±1 and ±2), redrawn 2% of frames;
noise σ 0.1; 20,000 training frames. Cells read one frame, so only the choice of pool can tell
the motion.

## Results [#results]

R² on clean next frames, K 1, active cells compete:

| Dynamics | Pools | Winner | Layer on top | Role | Pools used |
|---|---|---|---|---|---|
| 2 | 1 | 0.46 | 0.40 | — | 1 |
| 2 | 2 | 0.88 | 0.90 | 0.97 | 2 |
| 2 | 4 | 0.88 | 0.89 | 0.97 | 2–4 |
| 2 | 8 | 0.88 | 0.88 | 0.97 | 2–3 |
| 4 | 1 | 0.30 | 0.22 | — | 1 |
| 4 | 2 | 0.64 | 0.65 | 0.54 | 2 |
| 4 | 4 | 0.75 | **0.79** | 0.91 | 4 |
| 4 | 8 | 0.75 | 0.76 | 0.90 | 4–5 |

## Limits [#limits]

- Cells where bumps of different speeds meet are still predicted poorly (R² −0.5 to 0.1). Every pool
  moves everything in its patch, so no mix of outputs separates the objects; the input would have
  to be split.
- Branches still help where nothing routes the pools ([layer study](/studies/estimator-layer)), so
  they stay available.

## Reproduce [#reproduce]

`python scripts/template.py` → `results/estimator/template.json`

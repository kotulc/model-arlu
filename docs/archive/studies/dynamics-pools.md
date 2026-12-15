---
title: Per-Dynamic Pools - Control-Gated Learning and Surprise Routing
description: "One pool per action or direction, learning only under its control signal. Pools fire on 2–7% of frames from their own dynamic and 53–64% from others. Without any control signal, picking the pool with the lowest recent surprise identifies the dynamic 90–96% of the time and predicts nearly as well as a single pool given full information (action 0.92–0.93 vs 0.91–0.95; shift 0.79–0.81 vs 0.87–0.89)."
date: 2026-12-11
model: v3
tags: [population, surprise, routing]
---

# Per-dynamic pools: control-gated learning and surprise routing

> **Archived.** The current model is described under [Models](/models).

Idea: one pool per action or dynamic, trained only while its control signal is on, so every
other dynamic is out of its distribution and raises its surprise. No forced activation: the
surprise threshold is calibrated only while a pool learns. Script: `scripts/dynamics.py`;
results: `results/estimator/dynamics.json` (3 seeds).

## Summary [#summary]

| Question | Answer |
|---|---|
| Do pools flag other dynamics? | Yes: false alarms 2–7% on their own dynamic, 53–64% on others (near the moving bump) |
| With the control signal (oracle routing)? | Better than one pool with full information: shift 0.89–0.92 vs 0.87–0.89; action 0.97 vs 0.91–0.95 |
| Without it (route by lowest recent surprise)? | Picks the right dynamic 90–91% (shift, per cell) and 95–96% (action); R² 0.79–0.81 and 0.92–0.93 |
| Binary surprise or graded error for routing? | Equal |
| Without pools or information | One pool reading one frame: 0.50–0.52 (shift), 0.60–0.62 (action) |

- Surprise routing infers the dynamic from the world alone, one frame late: misses come at
  switches and where bumps of opposite directions meet.
- Requires labelled control signals during training and dynamics that persist for several
  frames.

## Setup [#setup]

| Item | Value |
|---|---|
| Pools | Layer defaults; cells read this frame's radius-2 patch only, so the dynamic must come from the pool |
| shift | 3 bumps, ±1 per frame, flip probability 0.02. Pools: left, right. Per-cell control: direction of the nearest bump within 3 pixels; cells without one learn in both |
| action | 1 bump, actions −1, 0, +1 redrawn with probability 0.05 per frame (persistent; the benchmark's 0.3 is too fast). Pools: one per action |
| Routing | Smoothed (0.5) rate of last frame's surprise or e²/(v + ε); shift per cell over its patch, action per pool over all cells; ties average |
| References | One pool reading one frame; one pool with full information (two frames, or the action one-hot) |
| Training / test | 20k frames / 2k frames, σ 0.1, learning off at test |

## Results [#results]

| World | One frame | Full information | Pools, oracle | Pools, surprise | Pools, error |
|---|---|---|---|---|---|
| shift | 0.50–0.52 | 0.87–0.89 | **0.89–0.92** | 0.79–0.81 | 0.79–0.81 |
| action | 0.60–0.62 | 0.91–0.95 | **0.97** | 0.92–0.93 | 0.91–0.92 |

| World | Picks right pool: surprise | Picks right pool: error | Fires on own dynamic | Fires on others |
|---|---|---|---|---|
| shift | 0.90–0.91 | 0.89–0.91 | 0.05–0.07 | 0.61–0.64 |
| action | 0.95–0.96 | 0.94–0.95 | 0.02–0.03 | 0.53–0.54 |

## Next [#next]

| Idea | Why |
|---|---|
| Faster switching (action 0.3) and routing that reacts within a frame | Routing lags one frame; settling steps could test candidate pools before committing |
| Learned or unlabelled control signals | Recruit a new pool when every pool is surprised (as in [surprise gating](/studies/population/pools/holding)) |
| Pool surprise as an action/state readout | The picked pool is an inferred discrete state, usable as input downstream |

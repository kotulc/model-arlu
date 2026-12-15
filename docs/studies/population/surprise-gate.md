---
title: Surprise Gating
description: "Surprise as a learning gate for estimator pools on a sequential shift world. Gating each cell's learning by its own surprise is too sparse to learn anything. Consolidating a pool when its surprise rate jumps, recruiting a second pool, and routing by the lower surprise rate keeps both regimes (R² 0.87 and 0.81; alternating 0.82 vs 0.37 for one pool)."
date: 2026-12-11
level: Population
tags: [population, surprise, learning]
---

# Surprise-gated learning between pools

First study in the [propagation exploration area](/archive/models/candidates#exploration): can
surprise decide *when* and *where* [estimator layers](/studies/cell/estimator-layer) learn, so a
new regime doesn't overwrite an old one? Script: `scripts/surprise_gate.py`; results:
`results/estimator/surprise-gate.json` (3 seeds).

## Summary [#summary]

| Question | Answer |
|---|---|
| Gate each cell by its own surprise? | No. Cells learn on 0.1–0.7% of frames, calibration stalls, R² ≤ 0.33 even on a stationary world (always learning: 0.87–0.89) |
| Gate a second pool by the first pool's surprise, per cell and frame? | No. B learns on about 3.5% of cell-frames, never calibrates, and its low surprise rate wins the routing with garbage output (speed 1 R² −0.9 to −2.2) |
| Learn the residual of a frozen pool? | No: keeps speed 1 partly (0.44–0.79), loses speed 2 (−0.25 to −0.18) |
| Consolidate a pool and recruit another? | Yes. Speed 1 R² 0.87–0.88 and speed 2 0.79–0.83 are both kept; alternating regimes 0.82–0.83 (one pool: 0.36–0.39) |
| Can surprise trigger that without a phase label? | Yes (**recruit**): A holds when its surprise rate exceeds 3× its own baseline; matches the hand-switched result in every seed |

Takeaways:

- Surprise works as a **pool-level** switch (rates over many cells and frames), not a per-cell,
  per-frame gate.
- Surprise rates are comparable between pools only when **both are calibrated**; an untrained
  pool looks confident.

## Setup [#setup]

| Item | Value |
|---|---|
| World | [Shift task](/studies/cell/world-benchmark), 32 pixels, σ 0.1 observation noise |
| Schedule | Sequential: 10k frames at speed 1, then 10k at speed 2. Stationary: 20k at speed 1 |
| Pools | `EstimatorLayer` defaults (K 4, signed, shared); input: 2 frames of a radius-2 patch |
| Test | Learning off; 2k frames at speed 1, at speed 2, and alternating every 200 frames |
| Routing | The pool with the lower surprise rate (smoothed over about 10 frames, one frame late) predicts |

| Condition | A learns | B learns |
|---|---|---|
| single | Always | — |
| single on surprise | Where surprised | — |
| pair ungated | Always | Always |
| pair B gated | Always | Where A is surprised (phase 2) |
| pair gated | Phase 2: where A was not surprised last frame | As B gated |
| pair A frozen | Phase 1 only (hand switch) | Phase 2 |
| pair residual | Phase 1 only | Phase 2, target T − z_A where A is surprised; output z_A + z_B |
| pair recruit | While rate_A ≤ 3 × base_A | While A holds |

Recruit: base_A starts at 1 and tracks rate_A slowly (0.001 per frame) while A learns, so A
must first converge before it can hold. Starting base_A low (0.05) froze untrained A at once.

## Results [#results]

Test R², range over 3 seeds. Rerun 2026-12-11 with the bounded estimate (tanh squash) and
the gate-weighted shared update ([forage agent](/archive/studies/forage-agent#findings)); conclusions
unchanged from the first run.

| Condition | Speed 1 | Speed 2 | Alternating |
|---|---|---|---|
| single | −0.11 to −0.04 | 0.79–0.83 | 0.36–0.39 |
| single on surprise | −0.29 to −0.11 | −0.13 to 0.06 | −0.19 to −0.04 |
| pair ungated | −0.10 to −0.03 | 0.79–0.83 | 0.36–0.38 |
| pair B gated | −2.05 to −1.00 | −0.54 to 0.81 | −0.89 to −0.14 |
| pair gated | −2.21 to −0.93 | −0.59 to 0.81 | −0.77 to −0.12 |
| pair residual | 0.44–0.79 | −0.25 to −0.18 | 0.10–0.29 |
| **pair A frozen** | **0.87–0.88** | **0.79–0.83** | **0.82–0.83** |
| **pair recruit** | **0.87–0.88** | **0.79–0.83** | **0.82–0.83** |

Stationary (speed 1 only): always learning 0.87–0.89; on surprise −0.01 to 0.33 (first run
0.35–0.39, one seed −0.62), learning on 0.4% of cell-frames.

In the alternating test each pool alone scores only 0.2–0.4; routing by surprise rate is what
reaches 0.82.

## Limits and next steps [#next]

| Limit | Next |
|---|---|
| Two pools, two regimes; a third regime would overwrite B | A pool bank: recruit the next free pool; release or merge rarely used ones |
| A never resumes learning on familiar input once held | Resume when its rate returns near base (hysteresis between the two levels) |
| Routing picks one pool | Weight pools by surprise (confidence) instead of hard selection |
| Regimes differ only in speed | Action world; noise changes; masked or recurrent pools |

---
title: Recruiting Per-Dynamic Pools Without Labels
description: "Pools recruited by surprise alone discover the three actions of the action world without labels and match or beat labelled pools (R² 0.92–0.96). A compact bank needs three fixes: an absolute familiarity test on active cells, sustained novelty before recruiting, and pruning by lifetime wins; with merging of redundant pools it ends with exactly 3 of 10."
date: 2026-12-11
model: v3
tags: [population, surprise, unsupervised]
---

# Recruiting per-dynamic pools without labels

Follows [per-dynamic pools](/studies/dynamics-pools), which needed a labelled control signal
in training. Here pools are recruited and trained by surprise alone. Script:
`scripts/recruit.py`; results: `results/estimator/recruit.json` (3 seeds).

## Summary [#summary]

| Question | Answer |
|---|---|
| Does recruitment find the dynamics? | Yes: three pools, one per action, take 94–99% of all learning frames |
| Accuracy without labels? | R² 0.96 (switch 0.005), 0.93–0.95 (0.02), 0.90–0.92 (0.05); labelled pools at 0.05: 0.92–0.93 |
| Routing at test | Picks a pool trained on the current action 99% (0.005), 98% (0.02), 94–95% (0.05) |
| Purity (share of a pool's learning from its main action) | 0.95–0.98, 0.86–0.94, 0.69–0.83: faster switching mixes in transitions |
| Compact bank? | Basic rule: fills any bank on switch transients. With sustained novelty, an absolute familiarity test, and lifetime pruning: 3–5 of 10 pools, all actions found, best accuracy ([below](#compact)) |

Applies wherever a control signal would otherwise be needed (actions in a game, classes in
classification): pools split the input stream into dynamics they can each predict.

## Rule [#rule]

| Case | What learns |
|---|---|
| Familiar: the trained pool with the lowest recent surprise rate is within 3× its baseline | That pool; its baseline tracks its rate |
| Novel: every trained pool is surprised | The novice (recruited from the bank if there is none) |
| Novice after 100 learning frames | Joins the trained pools; baseline = its rate then |

Rates: mean surprise over cells, smoothed at 0.5, from last frame. Test: lowest rate among
trained pools predicts (no labels). Cells read this frame's patch only; no action input.

## Results [#results]

| Switch probability | Pools trained | R² | Picks right | Purity |
|---|---|---|---|---|
| 0.005 | 6 (3 large) | 0.958–0.963 | 0.994–0.996 | 0.947–0.979 |
| 0.02 | 6 (3 large) | 0.932–0.948 | 0.978–0.984 | 0.859–0.935 |
| 0.05 | 6 (3 large) | 0.903–0.919 | 0.943–0.952 | 0.689–0.831 |

References at 0.05 ([dynamics study](/studies/dynamics-pools)): labelled pools with surprise
routing 0.92–0.93, label routing 0.97; one pool with the action as input 0.91–0.95.

## Compact banks: sustained novelty and pruning [#compact]

The basic rule fills any bank (10 of 10) on switch transients. What fixed it, in order:

| Change | Why |
|---|---|
| Sustained novelty: 5 novel frames in a row before the novice learns | Transients at switches train nothing |
| Absolute familiarity: surprise among active cells (a patch pixel above 0.5) at most 0.25 | Pools fire on 2–7% of active cells on their own dynamic and 53–64% on others, so one limit separates them. The relative baseline drifted up in pools that mixed two actions until both looked familiar |
| Release a novice not trained within 1000 frames | Stalled novices return to the bank |
| Prune by lifetime wins: fewer than 100 in the first 2000 frames after training | Pruning by recent use released valid pools whose action was absent for a while, then re-learned it |

Tried and dropped: a novice that holds when its own rate jumps (an untrained novice is always
surprised, so it never finishes); a baseline that rises slower than it falls (constant
recruiting, churn).

Bank of 10, 3 seeds; R² / pools trained at the end.

| Rule | Switch 0.005 | 0.02 | 0.05 |
|---|---|---|---|
| basic (relative, no releases) | 0.956–0.963 / 10 | 0.928–0.947 / 10 | 0.903–0.916 / 9–10 |
| absolute | 0.940–0.957 / 10 | 0.935–0.940 / 10 | 0.901–0.913 / 10 |
| absolute, sustained | 0.955–0.962 / 4–10 | 0.932–0.941 / 4–10 | 0.874–0.916 / 4–10 |
| absolute, sustained, pruned | 0.960–0.963 / 3–4 | 0.944–0.945 / 3–5 | 0.917–0.926 / 3 |
| **+ merge** | **0.960–0.962 / 3** | **0.943–0.949 / 3** | **0.918–0.926 / 3** |

With all three fixes every seed finds all three actions; routing picks a right pool 95–99.6%
and purity is 0.87–0.99. Labelled pools at 0.05: 0.92–0.93.

**Merge** (redundancy, not weight averaging: pools with nonlinear branches and different
starts encode the same function differently, so their average is neither). Two pools are
redundant when at least half of the weaker one's wins came on frames where the other was also
familiar; the weaker is released and the survivor learns those frames from then on. With it
every run ends with exactly 3 pools, one per action (purity 0.93–0.99). Cost: churn, 10–39
recruit/release cycles per 20k frames.

## Next [#next]

| Idea | Why |
|---|---|
| Per-cell recruitment on shift (several objects, different dynamics at once) | Dynamics differ by place, not only by frame |
| Pong-style world or Atari | Actions as the dynamics to discover |

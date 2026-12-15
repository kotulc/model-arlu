---
title: Forage Agent - World Model, Value, and Planning from Estimator Layers
description: "A complete agent built only from estimator layers learns to forage online: per-action world-model pools, a TD value, and planning by imagined rollouts. Surprise-gated (familiar-only) world-model learning makes the learned model as good as the true one and makes 4-step recurrent rollouts pay off (9.0–9.4 rewards per 100 steps; oracle 10.8, random 0.4). With a world-centred view the value needs the agent's position as context and shared weights (8.7–9.1 with the true model)."
date: 2026-12-11
model: v3
tags: [agent, world-model, value, planning]
---

# Forage agent: world model, value, and planning from estimator layers

> **Archived.** The current model is described under [Models](/models).

First closed loop toward the goal of growing an agent for any environment: every part is an
[estimator layer](/studies/cell/estimator-layer), learning online from the first step. Script:
`scripts/forage.py`; results: `results/estimator/forage.json` (3 seeds, 20k steps).

## Summary [#summary]

| Question | Answer |
|---|---|
| Does the loop work? | Yes. Egocentric view: 7.0–7.9 rewards per 100 steps with plain learning; random 0.4, oracle 10.8 |
| Surprise in the world model? | Learning only on familiar frames (one-off events such as the food reappearing train nothing) lifts the agent to 8.5–9.1, as good as the true model (9.0–9.4) |
| Recurrence (imagined rollouts)? | Hurts with plain learning (6.4–7.1); with familiar-only learning a 4-step rollout matches the true model: **9.0–9.4** |
| World-centred view (as in Atari)? | The value depends on agent and food together. Linear, 32 branches, or per-position cells fail (≤ 2.4). A value map read and trained through the agent channel, with shared weights, works: 8.7–9.1 with the true model, 4.2–9.5 learned |
| Exploration | A value that starts at exactly zero (all actions tie) explores until the first rewards; random initial values made the agent stay put (0.0) |

## Agent [#agent]

| Part | Built from | Learns toward |
|---|---|---|
| World model | One pool per action; local patches | The next frame; only the acting pool learns (the action is the control signal); familiar frames only after 200 learning steps |
| Value U(s) | One linear cell (ego), or a value map (allo) | TD: r(s) + γ U(s′), γ 0.9 |
| Policy | No extra learning | Imagine the next frame under each action; take the highest U (10% random). Rollout: follow each first action with greedy imagined steps; score = best discounted U |

Familiar: at most 25% of the pool's active cells (a patch pixel above 0.5) surprised.

## Results [#results]

Rewards per 100 steps, first and last quarter of 20k steps.

| View | Agent | First | Last |
|---|---|---|---|
| ego | random | 0.34–0.36 | 0.34–0.46 |
| ego | oracle (toward the food) | 10.3–10.9 | 10.8–10.9 |
| ego | learned model | 5.0–5.5 | 7.0–7.9 |
| ego | learned model, rollout 4 | 5.1–6.0 | 6.4–7.1 |
| ego | familiar-only model | 5.1–6.4 | 8.5–9.1 |
| ego | **familiar-only model, rollout 4** | 5.0–6.7 | **9.0–9.4** |
| ego | true model | 5.5–7.7 | 9.0–9.4 |
| allo | true model; value linear / branches / map | ≤ 0.06 | ≤ 0.04 |
| allo | **true model; value map shared** | 4.6–6.0 | **8.7–9.1** |
| allo | familiar-only model, rollout 4; map shared | 2.3–3.8 | 4.2–9.5 |

Seed checks on the allo agent (6 seeds): 9.2–9.6 on five; 4.2 on one, where one action pool's
agent channel never learned (dead branches, below).

## Findings [#findings]

| Finding | Consequence |
|---|---|
| Unpredictable events corrupt a world model that learns everything; rollouts compound it | Learn on familiar frames only: the surprise signal decides what the model learns |
| Calibrated surprise means "errors as usual", not "accurate": a broken pool is familiar with its own failure | Detecting failed pools needs a comparison (another pool, or a trivial predictor), not own surprise. Replacing pools by own familiarity destroyed good pools |
| Dead branches: when every positive-sign branch is off for an input, the cell can only push its estimate down, never recover | Leaky updates (`leak` 0.1) rescue partly (4.2 → 6.8) and cost 0.3–0.5 elsewhere; open |
| Conjunctions (agent × food) need context gating plus shared weights; neither alone works | Gating by an input channel is the per-dynamic pool idea with position as the context; sharing pools data across positions |
| Shared layers averaged updates over all cells, so gating most cells off shrank the step 32× | Fixed in the layer: updates are the gate-weighted mean over learning cells (at least 1) |

Layer additions from this study: `groups` (weight sets shared by groups of cells, e.g. per
channel) and `leak` (default 0).

## Toward growing agents [#grow]

| Piece | Status |
|---|---|
| Discover dynamics without labels | Done for pools ([recruitment](/studies/population/recruit-pools)); here the action is the control signal |
| World model with recurrence | Works when learning is surprise-gated |
| Value | TD on an estimator layer; needs context (which input is "self") for world-centred views |
| Policy | Planning with the model; no separate policy yet |
| Growth | Recruit, prune, merge exist for pools; not yet for value or for discovering the context channel |

Open problems, in order:

1. Robust cells: dead branches, detecting failed pools by comparison.
2. Discovering the context ("self") channel instead of naming it: e.g. the channel that
   responds to the agent's own actions.
3. Several objects and rewards; a Pong-style world; then Atari frames (2-D, shared kernels).
4. Evolution: randomize traits (limits, rates, K, connectivity) per agent and select by reward.

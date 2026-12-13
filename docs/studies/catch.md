---
title: What Limits the Agent on Catch
description: "Catch was held back by the world model: one pool per action can't represent a ball whose drift is hidden. Four shared pools that compete, a bias per branch, and learning from its own imagined frames raise catch from 0.47 to 0.74, level with a perfect world model at the same planning depth (0.75). Forage drops from 0.95 to 0.86. Planning deeper is limited partly by the learned reward map."
date: 2026-12-11
model: v3
tags: [agent, self-organization, planning]
---

# What limits the agent on catch

Uses the competition from [local specialization](/studies/local-pools) in the
[agent](/models/candidates/agent). Code: `arlu/agent.py`; script: `scripts/limits.py`, 5 seeds,
16,000 steps, scored on the last quarter with exploration off (0 random, 1 hand-written policy).

## Summary [#summary]

| Question | Answer |
|---|---|
| Was the world model the limit on catch? | Yes: 0.47 learned, 0.75 with a perfect one (4 imagined steps) |
| Do competing pools help? | Yes: 0.62. Three of the four pools take one ball drift each; the ball's next position is right 96% of the time, up from 37% |
| Can imagined objects be kept from fading? | Partly: learning from imagined frames and a bias per branch; catch 0.74 |
| Does it cost anything elsewhere? | Forage 0.95 → 0.86, unexplained; about 1.7× the time per step on catch. Chase rises, avoid is unchanged |
| Why doesn't planning deeper help? | In part the reward map: true rewards recover most of what a perfect model loses with depth on forage |

## Mechanisms [#mechanisms]

| Trait | What it does |
|---|---|
| `shared` 4 | Pools that learn whatever the action and compete in each channel |
| `tonic` | Every branch of a world cell also reads a constant 1 |
| `dream` | The world pools repeat each lesson from the frame the agent had imagined for that moment, in cells whose imagined patch came true |

## Results [#results]

Four imagined steps; mean of 5 seeds.

| Agent | Catch | Forage | Chase | Avoid | Mean |
|---|---|---|---|---|---|
| Default | 0.47 | **0.95** | 0.90 | 0.98 | 0.82 |
| `shared` | 0.62 | 0.91 | 0.94 | 0.99 | 0.87 |
| `shared`, `tonic` | 0.66 | 0.87 | 0.93 | 0.98 | 0.86 |
| `shared`, `dream` | 0.66 | 0.88 | 0.96 | 0.95 | 0.86 |
| `shared`, `tonic`, `dream` | **0.74** | 0.86 | 0.95 | 0.98 | **0.88** |
| Perfect world model | 0.75 | 0.80 | 0.94 | 1.00 | 0.87 |

The perfect model sees hidden state (the ball's drift) but not chance events: where new food or a
new ball appears is drawn anew. Value and reward maps are still learned.

## Planning depth [#depth]

| | Catch, depth 1 | 4 | 8 | Forage, depth 1 | 4 | 8 |
|---|---|---|---|---|---|---|
| Default | 0.39 | 0.47 | 0.44 | 0.92 | 0.95 | 0.90 |
| `shared`, `tonic`, `dream` | 0.59 | 0.74 | 0.71 | 0.87 | 0.86 | 0.87 |
| Perfect model | 0.55 | 0.75 | 0.84 | 0.92 | 0.80 | 0.56 |
| Perfect model and rewards | 0.55 | 0.76 | 0.80 | 0.92 | 0.91 | 0.78 |

| Finding | Evidence |
|---|---|
| The reward map misleads longer plans on forage | With a perfect model, true rewards raise depth 4 from 0.80 to 0.91 and depth 8 from 0.56 to 0.78. In one run the map gave about 0.6 at the food (true 1) and 0.2–0.3 one step away (true 0) |
| It is not the only cause | With true rewards, depth 8 is still below depth 1 |
| The agent's own forage drop is something else | It is there at depth 1, where the reward map is not used |

## Limits [#limits]

- Numbers are from before the agent was [simplified](/studies/ablation); `tonic` no longer exists.
- The variants were chosen on the same 5 seeds they are scored on.
- The number of shared pools was not varied.
- Why forage drops is partly open. One cause: when food is eaten and reappears, a pool that learned
  "food disappears" is trusted one step too long (wrong moves 21% against 9%). Predicting which pool
  follows which did not recover the score, nor did using one prediction source for all actions.
- Imagined objects still fade, only more slowly.

## Reproduce [#reproduce]

`python scripts/limits.py catch` (also `forage`, `chase`, `avoid`) →
`results/agent/limits-<env>.json`

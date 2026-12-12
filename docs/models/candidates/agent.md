---
title: Estimator Agent
description: "A general online agent built only from estimator pools: a per-action world model with surprise-gated learning, a discovered self (controllability), value and reward maps read at the self, and planning by batched imagined rollouts scored with n-step returns. Candidate pools with random traits are selected by their errors. Any (C, H, W) frames, any number of discrete actions."
status: experimental
model: v3
---

# Estimator agent

Code: `arlu/agent.py` (`Agent(shape, actions, seed, wrap, **traits)`); environments
`scripts/envs.py`; suite `scripts/suite.py`. Every part is a [bank](/models/candidates/estimator#banks)
of [estimator](/models/candidates/estimator) pools, learning online from the first step.

Interface: `action = agent.step(frame, reward)`, the reward being the one received on arriving
at the frame. Frames are (C, H, W) channels flattened; `wrap` says whether the frame wraps at
its edges (a ring or torus) or has borders (reads past them see 0).

## Parts [#parts]

| Part | Built from | Learns toward | Gate |
|---|---|---|---|
| State | The frame and the `hist` frames before it, stacked as channels | — | — |
| World model | Per action: `pools` candidate pools; a cell per pixel reads the (2 `radius` + 1)² patch at its position, own channel first, in every stacked frame; one weight set per channel | The next frame | Only the acting action's pools; after `warm` steps only frames familiar to the pool (at most `limit` of its active cells surprised) |
| Shared pool (`shared`) | One more world pool, whatever the action | The next frame | Every step, familiar frames after warm-up |
| Self | Controllability per channel: how much better the acting pool predicted that channel than the other actions' pools | — | — |
| Value | Linear maps: a cell per position reading the whole state relative to that position, one shared weight set, starting at zero | TD: `r + γ U(next)` | Positions of controllable activity (activity above `active`, weighted by controllability) |
| Reward | Same as value, without bootstrapping | `r` | Same as value |
| Planner | Batched greedy rollouts | — | — |

Active cells: a patch pixel above `active`. The world model's errors, skill, and familiarity
are measured on active cells, so empty background does not dominate.

## Step [#step]

| Order | What happens |
|---|---|
| 1 | Advance the state by the new frame |
| 2 | Learn from the last transition: controllability; the acting pools' skill and recent errors; world pools (gated); value and reward maps; selection |
| 3 | With probability `explore`, a random action |
| 4 | Otherwise score every action: imagine the next state under it, then `depth` − 1 greedy imagined steps, every root advanced in one batched call per depth |
| 5 | Score = the n-step returns along the path (predicted rewards, then the discounted value at depth n) combined by `plan`; a path stops where an imagined frame loses the self (no value) |
| 6 | Add curiosity `bonus (1 − skill) warm / (warm + uses)`: actions whose pool can't yet predict are tried, fading with experience |
| 7 | Best score; ties at random |

Skill of an action's pool: `1 −` its squared error / that of predicting no change, on active
cells.

## Selection [#selection]

| Bank | Candidates | Fitness (recent error) | Predicts |
|---|---|---|---|
| World, per action | `pools` | Squared error on active cells | The best; per channel the action's pool or the shared pool, whichever is better there |
| Value | `pools` | TD error | The best |
| Reward | `pools` | Reward error | The best |

Every candidate learns. Candidates beyond the first start with random traits (log-normal
spread `spread`); every `cull` uses the worst becomes a varied clone of the best (weights
included).

## State [#state]

| State | Meaning |
|---|---|
| `world`, `value`, `reward` | The banks (weights and statistics of every pool) |
| `pick`, `vpick`, `rpick` | Predicting pool per action; predicting value and reward maps |
| `werr`, `cerr`, `verr`, `rerr` | Recent errors: per world pool, per world pool and channel, per map |
| `ctrl` | Controllability per channel |
| `err`, `base` | Per action: the predicting pool's error and the no-change error, on active cells |
| `used`, `acts` | Per action: learning steps and uses |
| `S`, `prev` | Current state; last (state, action, reward) |

## Traits [#traits]

| Trait | Default | Role |
|---|---|---|
| `radius` | 1 | World-model patch radius |
| `k` | 4 | Branches per world cell |
| `leak` | 0.1 | Branch leak (rescues dead branches) |
| `eta`, `h` | 1.0, 0.1 | Learning rate and time step of every pool |
| `theta` | 2.0 | Surprise threshold |
| `pooling` | "surprise" | World pools' shared updates weighted by surprise |
| `gamma` | 0.9 | Discount |
| `explore` | 0.1 | Random action probability |
| `depth` | 4 | Imagined steps |
| `plan` | "mean" | n-step returns combined by mean (a uniform λ-return) or max |
| `bonus`, `warm` | 0.5, 200 | Curiosity bonus; warm-up steps (and curiosity fade) |
| `limit` | 0.25 | Familiar: at most this share of active cells surprised |
| `active` | 0.5 | Pixel level counted as activity |
| `ctrl_rate` | 0.01 | Rate of the controllability and error averages |
| `hist` | 0 | Earlier frames stacked into the state |
| `pools`, `cull`, `spread` | 1, 1000, 1.0 | Candidates per bank, steps between culls, trait spread of new candidates |
| `shared` | false | Add the shared (action-independent) world pool |

Study: [general agent](/studies/general-agent); earlier single-environment version:
[forage agent](/studies/forage-agent).

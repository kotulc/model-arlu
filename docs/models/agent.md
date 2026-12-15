---
title: Agent
description: "Populations working together to act for reward: a world model, a sense of self, value and reward, and a planner that imagines a few steps ahead. Any frames, any number of discrete actions, learning online."
level: Agent
---

# Agent

An agent is several [populations](/models/population), each with its own question. There are two so
far, and joining them is the next goal.

| | Planning agent (default) | Circuits that act |
|---|---|---|
| Built from | Pools of [cells](/models/cell) | One population of 16 random [circuits](/models/circuit) |
| Asks | What follows each action? Which channel am I? What is each state worth? | How much reward, and how much [surprise](/studies/agent/curiosity), follows each action? |
| Acts by | Imagining four steps ahead | Taking the best sum of the two answers |
| Solves | Four small games, mean 0.88 (1 = hand-written policy) | 14 of 14 [tiny worlds](/studies/agent/act#worlds), `recall` after 30,000 steps |
| Fixed by hand | The roles of its parts | Discount, random moves, how fast errors become usual |
| Weak at | Hidden motion (catch 0.67) | Luck: `casino` 0.91 → 0.77 while it gets bored |
| Code | `archive/arlu/agent.py` (archived) | `scripts/act.py`, `scripts/worlds.py` |

Replacing the planning agent's world model by one population of circuits ties on chase and avoid, and
falls behind on forage and catch ([study](/studies/population/prune#agent)).

The planning agent is archived: it comes back built from circuits. The rest of this page describes it as it was: `action = agent.step(frame, reward)`, the reward
being the one received on arriving at the frame. Frames are (C, H, W) channels, flattened, with pixels
from 0 to 1; `wrap` says whether the frame wraps at its edges or has borders (reads past them see 0).

## Parts [#parts]

| Part | Built from | Learns toward | Gate |
|---|---|---|---|
| State | The frame and the `hist` frames before it, stacked as channels | — | — |
| World model | Per action: `pools` candidate pools; a cell per pixel reads the (2 `radius` + 1)² patch at its position, own channel first, in every stacked frame; one weight set per channel | The next frame | Only the acting action's pools; after `warm` steps only frames familiar to the pool (at most `limit` of its active cells surprised) |
| Shared pools (`shared`) | World pools that learn whatever the action, for objects it doesn't move; they compete in each channel | The next frame | The channel's contest picks who learns its active cells (familiar frames after warm-up); every pool learns the rest |
| Imagination (`dream`) | The same world pools, reading the frame the agent had imagined for this moment | The next frame | As above, only cells whose imagined patch came true (within `active`) |
| Self | Controllability per channel: how much better the acting pool predicted that channel than the other actions' pools. The most controllable channel is the self | — | — |
| Value | Linear maps: a cell per position reading the whole state relative to that position, one shared weight set, starting at zero | TD: `r + γ U(next)` | Positions where the self is active (above `active`); an imagined frame without it has no value |
| Reward | Same as value, without bootstrapping | `r` | Same as value |
| Planner | Batched greedy rollouts | — | — |

Active cells: a patch pixel above `active`. The world model's errors and familiarity
are measured on active cells, so empty background does not dominate.

## Step [#step]

| Order | What happens |
|---|---|
| 1 | Advance the state by the new frame |
| 2 | Learn from the last transition: controllability; the acting pools' recent errors; world pools (gated); value and reward maps; selection |
| 3 | With probability `explore`, a random action |
| 4 | Otherwise score every action: imagine the next state under it, then `depth` − 1 greedy imagined steps, every root advanced in one batched call per depth |
| 5 | Score = the n-step returns along the path (predicted rewards, then the discounted value at depth n) combined by `plan`; a path stops where an imagined frame loses the self (no value) |
| 6 | Best score; ties at random |

## Selection [#selection]

| Bank | Candidates | Fitness (recent error) | Predicts |
|---|---|---|---|
| World, per action | `pools` | Squared error on active cells | The best; per channel the action's pool or the winning shared pool, whichever is better there |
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
| `contests`, `serr` | Per channel: the shared pools' contest; the recent error of its winner |
| `dreamt` | The current state as imagined one step earlier |
| `ctrl` | Controllability per channel |
| `used`, `acts` | Per action: learning steps and uses |
| `S`, `prev` | Current state; last (state, action, reward) |

## Traits [#traits]

| Trait | Default | Role |
|---|---|---|
| `radius` | 1 | World-model patch radius |
| `eta`, `h` | 1.0, 0.1 | Learning rate and time step of every pool |
| `theta` | 2.0 | Surprise threshold |
| `pooling` | "surprise" | World pools' shared updates weighted by surprise |
| `gamma` | 0.9 | Discount |
| `explore` | 0.1 | Random action probability |
| `depth` | 4 | Imagined steps |
| `plan` | "mean" | n-step returns combined by mean (a uniform λ-return) or max |
| `warm` | 200 | Warm-up steps before pools learn only familiar frames |
| `limit` | 0.25 | Familiar: at most this share of active cells surprised |
| `active` | 0.5 | Pixel level counted as activity |
| `ctrl_rate` | 0.01 | Rate of the controllability and error averages |
| `hist` | 0 | Earlier frames stacked into the state |
| `pools`, `cull`, `spread` | 1, 1000, 1.0 | Candidates per bank, steps between culls, trait spread of new candidates |
| `shared` | 4 | Number of shared, competing world pools |
| `dream` | true | World pools also learn from the agent's own imagined frames |

World cells are linear (one branch) with a bounded output. Scores (last quarter of 16,000 steps;
0 random, 1 hand-written policy):

| Agent | Seeds | Forage | Catch | Chase | Avoid | Mean |
|---|---|---|---|---|---|---|
| Defaults: the self is the most controllable channel | 5–14 | 0.94 | 0.67 | 0.92 | 1.00 | 0.88 |
| Before: channels weighted by controllability | 5–14 | 0.90 | 0.66 | 0.95 | 0.96 | 0.87 |
| Before, without shared pools and `dream` ([ablation](/studies/agent/ablation)) | 0–4 | 0.93 | 0.48 | 0.80 | 0.96 | 0.79 |

With weighting, an agent imagined as vanished was valued at the rocks, near 0, which beat any
penalty: it chose to "vanish" instead of dodging.

## Open [#open]

| Question | Why it matters |
|---|---|
| A world model and values built from circuits, with planning | Planning gave the best scores; the circuits that act use none |
| The reward map misleads long plans | With a perfect model, planning 8 steps on forage scores 0.56, and 0.78 with true rewards ([study](/studies/agent/catch#depth)) |
| Value maps read the whole frame | Their index grows with the square of the pixels: no path to large frames |
| Frames must be 0 to 1 | The agent is independent of reward scale, not of pixel scale |

---
title: Learning to Act
description: "One population of small random circuits learns which action pays in 13 of 14 tiny worlds with a single setting, two of them only in longer runs. Three parts matter most: scaling every signal automatically, valuing everything that follows, and keeping up random moves for a while. Every circuit learns from every step; pruning to one winner costs little if it is slow."
date: 2026-12-13
level: [Population, Agent]
tags: [value, exploration, self-organization, selection, agent]
---

# Learning to act: populations, scaling, and exploration in tiny worlds

Follows [overproduce and prune](/studies/population/prune), where better predictions did not give better scores.
Here circuits learn the value of actions directly, in worlds small enough to test an idea in minutes.
Code: `scripts/actors.py`, `scripts/worlds.py`. Rerun with the [sign of use](/studies/circuit/rules). The current
agent, `scripts/act.py`, gets the same scores from the [shared circuit module](/studies/population/module#results).

## Summary [#summary]

| Question | Answer |
|---|---|
| Can a population of circuits learn to act from reward alone? | Yes: every agent in 11 of 14 worlds within 10,000 steps, 13 within 30,000 |
| Does signal scale matter? | Most of all: without automatic scaling, rewards × 0.01 drop the mean from 0.68 to 0.08. With it nothing changes (0.81 for both) |
| What breaks the habit of standing still? | Random moves kept up for a while, and valuing what comes after the next reward |
| Can all circuits learn at once and only the best be kept? | Yes, if pruning is slow: 0.81, the same as keeping all 16 |
| Do two populations work together better than one? | Not yet: curiosity from a second population helps one world and spoils another |
| Does it carry over to the [agent](/models/agent)? | Held random moves: no difference. The agent was already independent of reward scale |

## Worlds [#worlds]

A frame has 14 inputs (12 places, 2 bits). Actions: left, right, stay. 24 agents per world run as one
tensor, each with its own life; nothing is shared or replayed.

| World | Tests |
|---|---|
| `xor` | Immediate reward for a combination of inputs |
| `walk`, `far` | Finding a reward 6 or 11 steps away |
| `trap`, `lure` | A penalty, or a small reward, next door; the real reward further away |
| `goal`, `noisy` | A visible cue decides which end pays; with random inputs |
| `cue`, `recall` | The cue shows once: remember it for 2 or 4 steps |
| `key`, `hidden` | Fetch a key, then open the door; with the key out of sight |
| `swap` | The end that pays changes without notice |
| `xgoal` | Two cues combined decide which end pays |
| `casino` | Pure luck on one side, a sure smaller reward on the other |

## The population [#population]

| Part | Rule |
|---|---|
| Circuits | 16, as in [overproduce and prune](/studies/population/prune#recipe), same bounds, no tolerance (since: [relative to the jump](/studies/circuit/tolerance)) |
| Answers | Three cells per circuit: how much reward follows each action |
| Target | The reward plus 0.9 × the best answer for the next frame |
| Scale | Frames and targets mapped to −1..+1 by the running range of each |
| Learning | Every circuit, from every step, whoever chose the action |
| Choice | The circuit with the least recent error |
| Exploration | 10% of moves are random, each kept up for about 3 steps |

## Results [#results]

Seeds not used for choosing anything. Last quarter of 10,000 steps; 1 = perfect policy. Random moves
are included, so about 0.9 is the ceiling.

| World | All parts | Random signs | Scale set by hand | Single random moves | Next reward only | One circuit | Pruned to one |
|---|---|---|---|---|---|---|---|
| `xor` | 0.90 | 0.90 | **0.76** | 0.90 | 0.90 | 0.89 | 0.90 |
| `walk` | 0.92 | 0.92 | 0.86 | 0.90 | 0.92 | 0.92 | 0.92 |
| `trap` | 0.84 | 0.84 | 0.83 | 0.87 | 0.84 | 0.85 | 0.84 |
| `goal` | 0.89 | 0.88 | 0.84 | 0.87 | 0.84 | 0.88 | 0.89 |
| `cue` | 0.87 | 0.86 | 0.85 | **0.57** | **0.03** | 0.85 | 0.87 |
| `key` | 0.89 | 0.89 | **0.77** | 0.89 | 0.89 | 0.89 | 0.90 |
| `swap` | 0.91 | 0.90 | 0.88 | 0.89 | 0.91 | 0.90 | 0.90 |
| `far` | 0.89 | 0.89 | 0.77 | 0.85 | 0.89 | 0.89 | 0.89 |
| `lure` | 0.92 | 0.92 | 0.87 | **0.38** | 0.92 | 0.92 | 0.92 |
| `recall` | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | -0.01 | 0.00 |
| `hidden` | 0.71 | **0.58** | **0.22** | **0.30** | 0.70 | **0.38** | 0.71 |
| `xgoal` | 0.77 | 0.74 | **0.11** | **0.56** | **0.20** | 0.67 | 0.80 |
| `noisy` | 0.89 | 0.88 | 0.86 | 0.88 | 0.85 | 0.88 | 0.88 |
| `casino` | 0.91 | 0.90 | 0.86 | 0.90 | 0.85 | 0.90 | 0.90 |
| **Mean** | **0.81** | 0.79 | 0.68 | 0.70 | 0.70 | 0.77 | 0.81 |
| **Mean, rewards × 0.01** | **0.81** | | 0.08 | | | | |

After 30,000 steps: `hidden` 0.86, `xgoal` 0.89 (every agent above 0.35), `recall` still 0.

## Findings [#findings]

| Finding | Evidence |
|---|---|
| Small signals are lessons the circuit can't hear | Rewards scaled by hand to keep sums within ±1 left errors near 0.1. Simple worlds were still solved; combinations and memory were not |
| One range per kind of signal, not per input | An input that never changes would have its noise blown up to full size |
| Valuing only the next reward makes agents stand still | In `cue`, an agent that lost the cue sees a coin flip worth 0. Finishing the trial is worth it only for the new cue that follows |
| Single random moves rarely lead anywhere | They are undone one step later. Kept up for a while they reach the ends: `cue` 0.57 → 0.87, `lure` 0.38 → 0.92 |
| A population helps where features must be built | `hidden` 0.71 against 0.38 for one circuit, `xgoal` 0.77 against 0.67; no gain elsewhere |
| Pruning too soon drops good circuits | `xgoal`, dropping one per 300 steps: 0.46; per 500 steps: 0.68; keeping all: 0.71 (screening seeds) |

## Tried and dropped [#dropped]

Screening runs, 24 agents per world.

| Idea | Result |
|---|---|
| Circuits take turns choosing | Worse: `xor` 0.51, `xgoal` 0.00 (best four take turns) |
| Act where circuits disagree | No better than single random moves |
| Vote, or average of all answers | `xor` 0.64 and 0.42, against 0.89 for the best circuit (first version) |
| Restart the worst circuit | Mean 0.79 against 0.83 keeping all; no help in `swap` |
| Credit the last few decisions too | Tie at best; worse with full credit |

## Two populations [#two]

Watchers are the same circuits with no look-ahead: they predict only the next reward. Actors get a
bonus where the watchers are still wrong, and may read the best watcher's cells.

| | `recall` | `casino` | `hidden` | `xgoal` |
|---|---|---|---|---|
| Actors alone | 0.00 | 0.89 | 0.27 | 0.70 |
| Bonus for surprise | 0.03 | 0.28 | 0.21 | 0.77 |
| Bonus for surprise, and reading | **0.28** | **0.32** | 0.17 | 0.69 |
| Bonus where watchers disagree | 0.00 | 0.89 | 0.36 | 0.73 |
| Reading only | 0.00 | 0.89 | 0.17 | 0.61 |

Surprise opens `recall` for a third of the agents but is addicted to luck. Disagreement ignores luck,
and also `recall`, where all watchers agree on 0.

## In the agent [#agent]

Last quarter of 16,000 steps, 5 seeds, random moves included (so lower than in other tables):

| | Forage | Catch | Chase | Avoid |
|---|---|---|---|---|
| Single random moves (default) | 0.83 | 0.60 | 0.84 | 0.90 |
| Held random moves | 0.81 | 0.60 | 0.85 | 0.91 |

No difference, so the default stays. On forage and catch, rewards × 0.01 gave identical scores. Frames are different: the
agent's bounds and its `active` threshold assume pixels from 0 to 1.

## Limits [#limits]

> Since then agents are [curious](/studies/agent/curiosity), and `recall` is solved after 30,000 steps.


- `recall` is unsolved. Agents idle (4 trials per 100 steps of a possible 25) and guess. Circuits
  that only watch random moves do start to learn it: 69% of outcomes right after 20,000 steps.
- Discount, share of random moves, how long they last, and the forgetting rates are set by hand.
- Every input is visible at once. Grids, shared weights, and planning are not tested here.

## Reproduce [#reproduce]

`python scripts/actors.py` → `results/agent/actors.json` (about 10 minutes): the results table. Screening
runs, two populations, and the agent comparison used temporary scripts.

---
title: Overproduce and Prune
description: "Make many small circuits with random traits, let all learn, drop the ones that predict worst. One module with one set of bounds solves 96% of starts on twelve logic, state, and delay puzzles and finds catch's wiring by itself. Recruiting new circuits beats pruning when the world changes. As the agent's only world model it ties the pools in two of four environments."
date: 2026-12-13
level: [Circuit, Population]
tags: [self-organization, recruitment, selection, memory, circuits]
---

# Overproduce and prune: recruiting circuits from random populations

Follows [growing circuits](/studies/circuit/grow). The aim: fix no architecture in advance; apply the
[estimator](/models/cell) and one recruitment strategy to any problem. Code:
`scripts/crowd.py` (`Crowd`), `scripts/prune.py`.

> Numbers here are from before [sign of use and renewal](/studies/circuit/rules), which raised single circuits
> to 89%, populations to 98%, and the ball to 0.83. Size and longest delay are now fixed.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can one recipe serve different problems? | Yes: the same module and bounds for puzzles (96% of starts) and catch's grid (paddle 0.97, ball 0.67) |
| Is there a cost? | On the grid: settings chosen for the ball alone reach 0.89 |
| Does selection find good wiring? | Yes: in 20 of 20 agent runs, separate weights per action for the paddle and not for the ball |
| Recruits or pruning only? | Recruits, if the world changes: better at the same cost. In a fixed world, no difference |
| Can it be the agent's whole world model? | Not yet: ties on chase and avoid, behind on catch and forage |

## The recipe [#recipe]

| Part | Rule |
|---|---|
| Cell | One weighted sum, a bias, a bounded output |
| Reads | The frame, the circuit's other cells, and (some cells) its memory of the last step |
| Memory | The last frame and outputs; an answer that was wrong is replaced by what really happened |
| Signal | Every cell hears the output's errors, with a random fixed sign; below the tolerance they count as none |
| Draws | Per circuit: the traits below. Per cell: weights, signs, delay, whether it reads the memory |
| Selection | Recent squared error, averaged over actions. Start with 24; drop the worst every 300 steps |
| Recruits | Once 8 remain, the worst circuit older than 1,500 steps starts anew |

## Bounds [#bounds]

Two rounds of random search (4,720 circuits on ten puzzles and catch), then one-at-a-time
checks on the ball. Wide bounds fail jointly: each trait looks tolerable alone, but few circuits
draw all of them well.

| Trait | Searched | Final | Why |
|---|---|---|---|
| Cells | 1–16 | 6–12 | Small circuits fail on delays and the ball |
| Learning rate | 0.05–4 | 0.35–1.0 | Puzzles peak near 0.45, the ball near 0.9 |
| First weights | 0.05–3 | 0.2–1.0 | Matters little below 1.5 |
| Tolerance | 0–0.9 | 0.2–0.4 | Both peak near 0.3 |
| Cells reading the memory | 0–100% | 50–100% | Half: ball 0.81 instead of 0.89 |
| Longest delay | 0–8 | 1–6 | Needed for 3 or more steps ago |
| Separate weights per action | Coin | Coin | Paddle 0.92 with, 0.36 without; ball 0.11 and 0.26 |
| Remembers the last frame | Coin | Always | Ball 0.89 with, 0.41 without |
| Ignores some inputs | 0–60% | Never | Never clearly helped |

| Unused seeds | Wide | Final |
|---|---|---|
| Puzzles, one circuit | 32% | **75%** |
| Puzzles, best of 24 | 87% | **95%** |
| Ball, 4 imagined steps ahead, best of 12 | 0.33 | **0.60** |

## Results [#results]

Other unused seeds. Puzzles: 10 starts, 12,000 steps. Catch: 24 circuits per channel, 10 streams,
8,000 steps of random actions.

| Problem | One circuit | Best of 8 | **24 pruned to 4** | Any of 24 |
|---|---|---|---|---|
| Hold, store, flip | 92–100% | 90–100% | **100%** | 100% |
| XOR, choose, spot a change | 95–97% | 100% | **100%** | 100% |
| 1, 2, 3 steps ago | 100%, 99%, 70% | 100% | **100%** | 100% |
| 5 steps ago | 10% | 50% | **100%** | 100% |
| Count to 3 | 15% | 80% | **80%** | 100% |
| Parity 4 | 6% | 40% | **70%** | 80% |
| **Mean of twelve** | 73% | 88% | **96%** | 98% |

Catch: paddle right 0.97 (worst stream 0.94), ball 4 imagined steps ahead 0.67 (worst 0.29).

## Recruits when the world changes [#change]

Five puzzles on the same inputs follow one another without notice: six phases of 5,000 steps, 10
seeds of 8 starts. Share right in phases 2–6:

| Strategy | Live circuits | Halfway through a phase | At its end |
|---|---|---|---|
| Prune to 4 | 6 | 0.57 | 0.70 |
| Prune to 8 | 9 | 0.60 | 0.72 |
| **Prune to 8, then recruit** | 9 | **0.65** | **0.76** |

Recruits gain 0.05 halfway (s.e. 0.02) and 0.04 at the end (s.e. 0.01); two earlier sets of seeds
agree. Replacing the worst by variants of the best did not help on the grid.

## One population in the agent [#agent]

The whole world model of the [agent](/models/agent) as one population: no pools per action,
shared pools, contest, familiarity, or lessons from imagination. Last quarter of 16,000 steps:

| World model | Forage | Catch | Chase | Avoid |
|---|---|---|---|---|
| Pools (default) | **0.93** | **0.66** | 0.92 | 1.00 |
| One population | 0.69 | 0.57 | 0.94 | 1.00 |
| One population, with recruits | — | 0.57 | — | — |

5 seeds; catch 10. Not adopted.

| Finding | Evidence |
|---|---|
| Not only a slow start | Catch after 32,000 steps: 0.63 against 0.70 |
| Forage's worst run failed at exploration, not prediction | One of five seeds scored −0.04 while every move was imagined right: it met almost no food and learned to stand still |
| A perfect model doesn't guarantee a good score either | [Planning 8 steps on forage](/studies/agent/catch#depth): 0.56, against 0.92 planning 1 step. There the reward map was part of the cause |

Earlier trials, with circuits beside the per-action pools:

| Finding | Evidence |
|---|---|
| Recent error misleads when experience is narrow | At a wall "the paddle stays" is always right, so circuits took it over and the planner saw no way out. Errors are now averaged over actions |
| The agent could choose to vanish | An imagined agent that faded was valued at other objects. Fixed: the [self](/models/agent#parts) is the single most controllable channel (avoid 0.96 → 1.00) |
| A lead on the seeds used for choosing did not hold | 0.91 against 0.88; on fresh seeds 0.86 each |

Next: [learning to act](/studies/agent/act), in worlds small enough to isolate value and exploration.

## Limits [#limits]

- Still set by hand: the bounds, the 3 × 3 reach, shared weights on the grid, selection's timing, and
  the menu of draws.
- Not cheaper: 24 circuits learn at first. The one-population agent takes about 4 times as long per step.
- The ball varies by stream (0.29–0.86).
- The changing world is made of puzzles; recruits are untested in an environment that changes.

## Reproduce [#reproduce]

| Results (`results/estimator/`) | From |
|---|---|
| `prune-puzzles.json`, `prune-catch.json`, `prune-change.json` | `python scripts/prune.py puzzles`, `catch`, `change` |
| Bounds, agent | Temporary scripts; not in the repository |

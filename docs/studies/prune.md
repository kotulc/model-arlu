---
title: Overproduce and Prune - Recruiting Circuits from Random Populations
description: "Instead of hand-set wiring and waking rules, make many small circuits with random traits, let all learn, and drop the ones that predict worst. The same strategy solves 94% of starts on twelve logic, state, and delay puzzles, and on catch's grid finds the wiring previously set by hand. In the agent, grown circuits do not yet beat competing pools."
date: 2026-12-12
model: v3
tags: [self-organization, recruitment, selection, memory, circuits]
---

# Overproduce and prune: recruiting circuits from random populations

Follows [growing circuits](/studies/grow). The aim: fix no architecture in advance; apply the
[estimator](/models/candidates/estimator) and one recruitment strategy to any problem. Script:
`scripts/prune.py` (puzzles).

## Summary [#summary]

| Question | Answer |
|---|---|
| Can selection replace hand-set rules? | Yes: gradual waking and sleep, and on the puzzles the tolerance and learning rate |
| Does it find good wiring? | On catch's grid, every winner matched the hand-made choices |
| What should selection judge? | Plain one-step error, before any tolerance |
| Replace losers, or only drop them? | Only drop them: simplest, cheapest, and best here |
| Does it help the agent? | Not yet: catch 0.60, competing pools 0.66 |

## The recipe [#recipe]

| Part | Rule |
|---|---|
| Cell | One weighted sum, a bias, a bounded output |
| Signal | Every cell hears every output error, each with its own random sign; below the tolerance it counts as none |
| Memory | An output keeps its own last answer, unless it was wrong: then what really happened |
| Draws | Per circuit: size, traits, wiring, within bounds. Per cell: weights, delay, whether it reads the last outputs |
| Selection | Start with 24 circuits; every 400 steps drop the one with the most recent error, until 4 remain. The one with the least answers |

## Puzzles [#puzzles]

Twelve puzzles, 10 starts each, not used for choosing the recipe; circuits of 2–16 cells, 14,000
steps. Share of starts solved:

| Puzzle | One circuit | Best of 8 | **24 pruned to 4** | Any of 24 |
|---|---|---|---|---|
| XOR, choose, 1 step ago | 98–100% | 100% | **100%** | 100% |
| Hold, store, flip | 92–98% | 100% | **100%** | 100% |
| 2 and 3 steps ago | 78%, 40% | 100% | **100%** | 100% |
| Spot a change | 62% | 90% | **100%** | 100% |
| Parity 4 | 33% | 100% | **90%** | 100% |
| Count to 3 | 22% | 70% | **90%** | 100% |
| 5 steps ago | 2% | 20% | **50%** | 50% |
| **Mean** | 68% | 90% | **94%** | 96% |

The growing rule reached 91% with one pool of 32 cells and 20,000 steps. The gain is fewer rules, not
less computing: 24 circuits average about 9 cells each before pruning.

### Which rules can go [#cuts]

| Change | Best of 8 | Puzzles | Decision |
|---|---|---|---|
| Growing rule | 91% | 8 | |
| Random size instead of waking | 89% | 8 | **Adopt**: simpler |
| + no tolerance | 82% | 8 | Keep one: counting fails |
| + truth never shown | 71% | 8 | Keep: counting 0% |

| Change (24 pruned to 4) | Solved | Puzzles | Decision |
|---|---|---|---|
| Random size, truth always remembered | 85% | 6 harder | |
| + random tolerance (0–0.5) and learning rate (1.5–6) | 90% | 6 harder | **Adopt** |
| + random wiring density | 75% | 6 harder | No: too few able circuits |
| Truth only after a mistake, random tolerance and rate | 92% | 6 harder | **Adopt** |

## On a grid: catch [#grid]

Two channels, paddle and ball, random actions. A circuit predicts one channel with 3 × 3 patches and
the same weights at every pixel. It draws which channels it reads, how it uses the action, whether it
remembers, and 0–16 hidden types.

| Wiring (8,000 steps) | Circuits per channel | Streams | Paddle right | Ball, 4 imagined steps ahead |
|---|---|---|---|---|
| Set by hand | 8 | 5 | 0.95 | 0.88 |
| Random | 8 | 5 | 0.93 | 0.44 |
| Random | 24 | 10 | 0.95 | 0.84 |

| Choice (24 circuits, 10 streams) | Paddle winners | Ball winners |
|---|---|---|
| Own weights per action | 10 | 0 |
| Reads its own channel | 10 | 10 |
| Remembers | 7 | 10 |

### Turnover [#turnover]

16,000 steps, 10 streams:

| Strategy | Live per channel (mean) | Ball, 4 steps ahead | Worst stream |
|---|---|---|---|
| 8, never replaced | 8.0 | 0.71 | 0.01 |
| 8, worst replaced by a new draw | 8.0 | 0.88 | 0.77 |
| 8, worst replaced by a variant of the best | 8.0 | 0.71 | 0.07 |
| **24, pruned to 4** | **6.8** | **0.93** | 0.87 |

On 8 other streams (12,000 steps) pruning reached 0.80, with one failure (0.04). There the new memory
rule scored the same (0.81), and random tolerance and rate less (0.71).

## In the agent [#agent]

| Finding | Evidence |
|---|---|
| Circuits that see the action can trap the agent | At a wall "the paddle stays" is always right, so they took over the paddle and the planner saw no way out |
| The agent could choose to vanish | Pushing into a wall faded the imagined agent, and its value was then read at other objects. Fixed: the [self](/models/candidates/agent#parts) is the single most controllable channel (avoid 0.96 → 1.00) |
| A lead on the seeds used for choosing did not hold | Circuits 0.91 against 0.88; on fresh seeds 0.86 each |
| Recruitment helps, but not enough | Catch, 10 seeds: one circuit 0.55, best of 4 0.60, competing pools 0.66. A perfect paddle changes nothing (0.59) |

## Limits [#limits]

- Pruning can't recover: if the world changes, dropped circuits are gone. Fresh recruits could.
- Selection only finds what can be drawn. Still set by hand: the bounds, the 3 × 3 reach, shared
  weights on the grid, and "own weights per action" as an option.
- Selection trusts recent error, which misleads when experience is narrow (the wall).
- 5–10 starts or streams per condition: differences under about 0.1–0.15 are uncertain.

## Reproduce [#reproduce]

| Results | From |
|---|---|
| Puzzles, main table (`results/estimator/prune.json`) | `python scripts/prune.py` |
| Cuts, grid, turnover, agent | Temporary scripts; not in the repository |

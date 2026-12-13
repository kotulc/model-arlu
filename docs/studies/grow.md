---
title: Growing Circuits - One Small Rule for Logic, State, and Delay
description: "A pool of identical cells grows a circuit for twelve puzzles from one shared error signal. Cells differ only by chance at birth, wake while answers are wrong, and sleep when not needed. In pools of 32 it solves 91% of starts on average, against 75% for the earlier rules, with fewer parts: no feedback connections, one past lesson per cell instead of three, no set reach. Pools of 8 are worse at delays."
date: 2026-12-12
model: v3
tags: [self-organization, recruitment, memory, circuits, ablation]
---

# Growing circuits: one small rule for logic, state, and delay

A simpler strategy from the [next study](/studies/prune) replaces waking and sleep.

Follows [circuits](/studies/circuits) and [memory circuits](/studies/circuit-memory). The aim is the
fewest rules from which useful circuits grow. Script: `scripts/grow.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can one rule handle logic, state, and delay without being told which? | Mostly. With 32 cells: nine of twelve puzzles in 95–100% of starts, parity 4 and counting in 88–90%, input from 5 steps ago in 20% |
| Do cells need feedback connections? | No. With one output every cell can hear the same error; with several, a random + or − per error is enough |
| Must the reach into the past be set? | Only a ceiling (8). Each cell is born with one random delay |
| Which rules can't go? | Learning from now and from a delay, the tolerance, gradual waking, the truth after a mistake |
| Does it work in small pools? | Less well: with 8 cells, input from 3 steps ago falls to 42% (earlier rules 88%) |

## The rule [#rule]

| Part | Rule |
|---|---|
| Cell | One weighted sum, a bias, a bounded output ([estimator](/models/candidates/estimator)) |
| Reads | The inputs, the other cells, and (by chance) the pool's last outputs |
| Signal | The output's error, the same for every cell; below 0.3 it counts as none |
| Lessons | Each cell learns from the signal now, and corrects what it did at its own delay |
| Birth | Random weights; a random delay (1 step with chance 1/2, 2 with 1/4, …); a coin for reading the last outputs |
| Waking | Only the output cell starts awake. While answers stay wrong, another wakes every 250 steps |
| Sleep | While answers stay right, the least used cell is switched off; it wakes again if errors return |
| Truth | While learning, a wrong answer is replaced by the true one before it is read |

## Results [#results]

40 starts per puzzle, not used for choosing the rules; 20,000 steps. Starts solved, and the median
circuit in cells (pools of 32).

| Kind | Puzzle | Earlier rules | **Growing rule** | Circuit | Growing rule, 8 cells |
|---|---|---|---|---|---|
| Logic | XOR | 95% | 100% | 2 | 100% |
| Logic | Choose A or B | 98% | 100% | 3 | 100% |
| Logic | Parity 4 | 8% | **90%** | 8 | 88% |
| State | Hold a switch | 100% | 100% | 2 | 100% |
| State | Store a value | 95% | 98% | 3 | 95% |
| State | Flip on each pulse | 98% | 100% | 3 | 100% |
| State | Count to 3 | 60% | **88%** | 10 | 75% |
| Delay | 1 step | 100% | 100% | 2 | 100% |
| Delay | 2 steps | 100% | 100% | 4 | 85% |
| Delay | 3 steps | 100% | 95% | 7 | 42% |
| Delay | 5 steps | 0% | 20% | 18 | 0% |
| Both | Spot a change | 52% | **98%** | 6 | 65% |
| | **Mean** | 75% | **91%** | | 79% |

Earlier rules: "told" in the [memory study](/studies/circuit-memory) (random feedback weights, three
past lessons per cell, no sleep). With 8 cells they average 77%.

Without sleep the mean is the same (90%), and more cells stay awake (counting: 17 against 12).

## Ablation [#ablation]

From a fuller version that also had random feedback weights and replaced unused cells. Pools of 16,
mean of starts solved.

| One change (9 puzzles, 20 starts) | Mean | Decision |
|---|---|---|
| None | 83% | |
| Feedback: a random sign per cell | 93% | |
| Feedback: the same for every cell | 88% | **Adopt**: simplest |
| No sleep | 85% | Optional: keeps circuits small |
| No replacement | 84% | **Remove** |
| No tolerance | 82% | See below |
| All awake from the start | 80% | See below |
| No truth after a mistake | 68% | Keep: flipping 5%, counting 0% |
| No delayed lesson | 58% | Keep: 2 and 3 steps 0% |
| No lesson now | 25% | Keep |
| Ignore the slope of the bound | 23% | Keep |

| Changes together (10 puzzles, 40 other starts) | Mean |
|---|---|
| None | 81% |
| Same signal | 84% |
| + no replacement | 81% |
| + reading the last outputs by chance | **84%** (parity 4: 30% → 88%) |
| Same signal, no replacement, no sleep | 80% |
| + no tolerance | 70% |
| + all awake from the start | 63% |

Tolerance and gradual waking looked removable alone, but not once other parts were gone.

## Several outputs [#outputs]

With more than one answer, what should a cell hear? Starts solved (40 new starts), pools of 16 / 32.

| Puzzle (answers) | Sum of errors | One output, chosen at birth | Random sign per error | Random weight per error |
|---|---|---|---|---|
| Half adder, full adder (2) | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| XOR and flip (2) | 82 / 92 | 95 / 90 | 78 / 92 | 88 / 85 |
| Two stored values (2) | 18 / 12 | 70 / 85 | 88 / 80 | 90 / 85 |
| Count to 4, two bits (2) | 70 / 55 | 78 / 78 | 75 / 82 | 90 / 85 |
| XOR, AND, flip, 1 step ago (4) | 98 / 90 | 50 / 57 | 95 / 82 | 85 / 85 |
| **Mean** | 78 / 75 | 82 / 85 | **90 / 89** | **92 / 90** |

The general rule: each cell hears every error with its own random + or −, set at birth. With one
output that is as good as one shared signal (86% and 84% in the ablation). Summing fails when the
answers are alike, since cells can't tell whose error they hear.

## On a grid: catch's ball [#grid]

Can a grown circuit replace the agent's competing pools? Catch's ball drifts by −1, 0, or +1 columns a
step, which one frame doesn't show. Each cell type is repeated at every pixel with shared weights,
reads 3 × 3 patches, and hears the errors in its patch, each with a random sign. Twelve types, one
waking every 1,000 steps. Ball located in the next frame, from its second step on (random actions,
30,000 steps, 4 seeds):

| World model | Steps 0–6,000 | 12,000–18,000 | 24,000–30,000 |
|---|---|---|---|
| One output type alone | 0.47 | 0.54 | 0.54 |
| Competing pools (agent) | **0.92** | 0.94 | 0.94 |
| Grown circuit | 0.30 | 0.72 | **0.97** |
| Grown, can't read the last outputs | 0.34 | 0.40 | 0.42 |
| All types awake from the start | 0.37 | 0.86 | **0.97** |

The circuit finds by itself that it must remember where the ball was. It ends slightly ahead of the
competing pools, but learns more slowly.

## In the agent [#agent]

Waking and sleeping applied to the [agent's](/models/candidates/agent) shared pools, per channel: grow
until three new pools bring nothing, then shrink. 16,000 steps, 5 seeds, last quarter.

| Shared pools | Forage | Catch | Chase | Avoid | Mean |
|---|---|---|---|---|---|
| None | 0.91 | 0.43 | 0.89 | 0.96 | 0.80 |
| Fixed 4 | 0.90 | 0.70 | 0.94 | 0.97 | **0.88** |
| Self-sizing, up to 8 | 0.91 | 0.67 | 0.92 | 0.95 | 0.86 |

Close to the fixed number but not better, with more machinery and unstable sizes (3–7 pools for
catch's ball): not adopted.

## Limits [#limits]

- Differences under about 20 points on a single puzzle are uncertain.
- Each pool still stores its last 8 steps so that cells can look back.
- Without replacement, a small pool can run out of cells before a useful delay turns up.
- "Truth" needs the right answer after each step.

## Reproduce [#reproduce]

| Results (`results/estimator/`) | From |
|---|---|
| `grow.json` | `python scripts/grow.py` |
| `grow-cuts.json`, `grow-stack.json`, `grow-outputs.json` | Temporary variants of the fuller version; not in the repository |

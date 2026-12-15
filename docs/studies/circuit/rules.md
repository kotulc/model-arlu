---
title: Sign of Use and Renewal
description: "Two local rules make circuits far more dependable: a cell hears an error with the sign of the output's weight on it, and the cell the output uses least starts anew while the answer is wrong. Single circuits solve 89% of starts on the twelve puzzles instead of 73%, and catch's ball rises from 0.72 to 0.83."
date: 2026-12-13
level: [Cell, Circuit]
tags: [self-organization, memory, circuits, feedback]
---

# Sign of use and renewal

Two changes to how cells in a [circuit](/models/circuit) interact, after a search over about 25 variants. Code:
`scripts/crowd.py`, `scripts/rules.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can one circuit be made more dependable? | Yes: 73% → **89%** of starts on the twelve puzzles |
| Does it hold on problems nobody picked? | Yes: 54% → **66%** on randomly drawn ones |
| On a grid? | Ball 0.72 → **0.83** from sign of use. Renewal is neutral there |
| When acting? | Sign of use: mean 0.79 → **0.81**, `hidden` 0.58 → 0.71 |
| What is simpler now? | Two traits are fixed: 12 cells, delays up to 6 steps |

## The rules [#rules]

| Rule | Before | Now |
|---|---|---|
| **Sign of use** | Every hidden cell hears the output's error with a fixed random sign. The output must learn to fit that sign | It hears the error with the sign of the output's weight on it, so it moves the way that helps |
| **Renewal** | Wiring is drawn once; a badly drawn circuit stays bad | Every 250 steps, while the circuit is still wrong, the hidden cell the output uses least starts anew, unread at first |

**Example.** The answer is too low. The output reads cell A with weight −0.4. Under the old rule A might be told
"go up", which makes the answer even lower. Now it is told "go down".

| Detail | |
|---|---|
| Which weight? | For what the cell does now: the output's weight on it now. For what it did one step ago: the weight on its last value. For longer delays, or weights below 0.02: the fixed random sign |
| What is use? | Size of the output's weights on the cell × size of its answer, averaged over ~200 steps |
| Still wrong? | Mean squared error per output over ~100 steps above the squared tolerance |
| Who is spared? | Cells younger than 1,000 steps, and the output |

Sign of use reads the output's weights, but only their sign, and only one step back. Following the error through
all cells and steps was no better (below).

## Results [#results]

Unused seeds, 12,000 steps. Catch: 10 streams of 8,000 steps, ball located 4 imagined steps ahead.

| Rules | Puzzles: one circuit | Best of 8 | 24 pruned to 4 | Random problems: one circuit | Best of 8 | Ball (s.e. of gain) |
|---|---|---|---|---|---|---|
| Before | 0.73 | 0.90 | 0.93 | 0.54 | 0.66 | 0.72 |
| Sign of use | 0.80 | 0.92 | 0.98 | 0.59 | 0.71 | **0.84** (0.04) |
| Renewal | 0.79 | 0.95 | 0.98 | 0.60 | 0.69 | 0.71 (0.01) |
| Both | 0.81 | 0.97 | 0.99 | 0.63 | 0.72 | 0.81 (0.04) |
| Fixed size and delays only | 0.77 | 0.89 | 0.95 | 0.54 | 0.68 | 0.74 (0.04) |
| **All** | **0.89** | **0.98** | **0.98** | **0.66** | **0.73** | **0.83** (0.04) |

The paddle stays at 0.97–0.98. The worst ball stream rises from 0.47 to 0.76.

| One circuit | Before | All |
|---|---|---|
| Count to 3 | 0.17 | 0.61 |
| Parity 4 | 0.09 | 0.51 |
| 5 steps ago | 0.07 | 0.62 |
| 3 steps ago | 0.71 | 1.00 |
| The other eight | 0.97 | 1.00 |

| Finding | Evidence |
|---|---|
| Circuits no longer get stuck | Lab, 60,000 steps: parity 4 0.29 → 0.94, 5 steps ago 0.08 → 0.99, count to 3 0.62 → 0.98 |
| The rules help different problems | Sign of use: counting. Renewal: parity and delays |
| As good as the usual training, at this size | Lab, 60,000 steps: 12 plain recurrent cells trained by errors sent back through time pass 1.0 of random machines with 3 states and 0.5–0.6 with 4; a circuit 0.96 and 0.48. Cells with memory gates do better: 0.7–1.0 with 4 |
| Renewal needs the "still wrong" test per output | With errors summed over all pixels, chance events on the grid kept it going: ball 0.53 |

## Tried and dropped [#dropped]

Single circuits in a lab copy of the model, on the twelve puzzles and a family of random problems.

| Idea | Result |
|---|---|
| Follow the error through all cells and steps | No better than the sign of use (0.79 against 0.82) |
| The size of the weight too, not only its sign | No gain |
| Renew a random cell, or also when right | Worse (0.72) |
| New cells copy the best cell's delay | Worse (0.76 against 0.78) |
| One cell gates another | Clearly worse: 0.97 → 0.77–0.92 |
| Traces of past inputs instead of delays | 0.65–0.68 |
| Updates weighted by surprise | Worse (0.70) |
| Remember what every cell should have said | Worse |
| 16–24 cells, delays up to 8, all delays at once | No gain |
| No truth after a mistake | Still needed: flip 0.06, count to 3 0.00 |

## Limits [#limits]

- Hidden states of 4 or more values stay out of reach for one circuit (0.08): see
  [several questions](/studies/population/questions).
- Set by hand: 250 and 1,000 steps, 0.02.
- With signs that follow the weights, several outputs per circuit have only been tried in the acting worlds.
- Renewal is not used there: no gain, and harm without the "still wrong" test.
- The planning agent doesn't use these circuits yet.

## Reproduce [#reproduce]

| Results | From |
|---|---|
| `results/estimator/rules-puzzles.json`, `rules-random.json`, `rules-catch.json` | `python scripts/rules.py puzzles`, `random`, `catch` (20–50 minutes each) |
| `results/agent/act.json` | `python scripts/act.py` |
| "Lab", and what was dropped | Temporary scripts; not in the repository |

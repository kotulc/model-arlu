---
title: Leader and Council
description: "A population that answers like a cell, by a learned weighted sum of its circuits, beats letting the most accurate circuit speak. It needs a leader only to set goals where the truth is its own forecast. Also: which rules carry over from cells to circuits, how circuits remember, and runs on the GPU."
date: 2026-12-14
level: [Circuit, Population, Agent]
tags: [selection, self-organization, value, memory, circuits]
---

# Leader and council

Is a population just a cell one level up? Follows [one circuit module](/studies/population/module), where the most
accurate circuit spoke for all. Here the **council** speaks: one cell that reads every circuit's answer.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can a population answer like a cell? | Yes, and better: long lives 0.73 → 0.79, hidden states 0.76 → 0.82, catch's ball +0.02 |
| Does it work for choosing actions? | Yes, if the **leader**, the most accurate circuit, makes the forecast everyone learns from |
| Must circuits see the action to be of use? | No longer: with half of them blind to it, worlds go from 0.33 to 0.73 |
| Do all the cell's rules carry over? | No. Parts of a population need their own goal ([below](#rules)) |

## The rule [#rule]

| Role | Who | Does |
|---|---|---|
| Council | One cell per question, reading all its circuits | Answers and chooses. Learns slowly (rate 0.1) from its own error |
| Leader | The circuit with the least recent error | Sets the goal when the truth is a forecast: reward + 0.9 × *its* best answer |
| Circuits | All | Learn the same truth, each from its own error |

## Principles tested [#principles]

| Principle | If yes | If no | Result |
|---|---|---|---|
| **A whole combines its parts by learned weights, at every level** | One rule for cells and populations | Populations need selection | Yes |
| **Being useful takes care of itself** once all are combined | No rule for usefulness | Circuits must see the action | Yes: a blind circuit adds the same to every action, so it can't change the choice |
| **A council goes astray on its own forecast** | Steady the target | Mixing harms choices | Yes: −0.14 ± 0.02 with its own forecast, +0.04 ± 0.03 with a finished teacher's |
| **One voice is enough to steady it** | The leader forecasts, the council chooses | A separate slow copy is needed | Yes: level with the leader alone (−0.004 ± 0.005). Roles swapped: −0.12 ± 0.02 |
| **Parts hear the whole's error**, as cells do | Same learning at both levels | Circuits are solvers, not parts | **No**: hidden states 0.34 against 0.63 |
| **Use decides who stays**, as for cells | One rule for renewal | Error decides | No gain: 0.79 against 0.81 in lives |
| **Accurate circuits should be heard more loudly** | Loudness on top of weights | Weights suffice | No effect |
| **A circuit is one unit at one place** | Its cells ignore neighbouring copies | They work across space | **No**: ball 0.87 → 0.20 |
| **Two settling passes are enough** | Half the work | Keep four | No: ball −0.04 ± 0.02; puzzles level |

## Results [#results]

Module before and with the council, on the same unused seeds.

| Test | Leader speaks | Council speaks | Gain |
|---|---|---|---|
| Twelve puzzles | 0.988 | 0.996 | +0.008 ± 0.006 |
| Questions about 4 to 8 hidden states | 0.76 | 0.82 | +0.061 ± 0.018 |
| Long lives, problems passed (80 lives) | 0.73 | **0.79** | +0.054 ± 0.009 |
| Of these, combined problems | 0.59 | **0.68** | +0.097 ± 0.017 |
| 14 tiny worlds | 0.80 | 0.79 | −0.010 ± 0.008 |
| Same, half of the circuits blind to the action | 0.33 | **0.73** | +0.394 ± 0.048 |
| Catch, ball: 8, 16, 24 circuits | 0.71, 0.83, 0.84 | 0.73, 0.85, 0.86 | +0.02 ± 0.01 each |

On the seeds of the [module study](/studies/population/module#results), lives reach 0.80. The module was at 0.75 there and the
earlier engine at 0.80, so that gap is closed.

## Where leaders come from [#leaders]

Nobody is appointed. Measured on the second half of each problem, while the most accurate circuit led:

| Problem | Share of time the main leader leads | Leader right | Typical circuit right |
|---|---|---|---|
| Parity 4 | 85% | 100% | 26% |
| Count to 3 | 74% | 100% | 77% |
| XOR | 79% | 100% | 100% |

- On hard problems the leader is a true specialist. On easy ones many could lead and the role passes around.
- The council keeps this: weights grow for whoever is right, and the rest still add what they know.

## What carries over between levels [#rules]

| Rule | Cells in a circuit | Circuits in a population |
|---|---|---|
| Combined by learned weights | Yes | Yes |
| Weakest member starts anew | By use | By error |
| Learns from | The whole's error, with the sign of its weight | **Its own error** |
| On its own it is | A part of an answer | A complete solver |
| Leader | Fixed: the answer cell | Earned, and passed on |

## How a circuit remembers [#memory]

A cell keeps nothing but its weights. A circuit remembers by reading its own last outputs. Share of answers right when one
route is cut after learning:

| Puzzle | Whole | Without last inputs | Without last outputs |
|---|---|---|---|
| Store a bit | 1.00 | 1.00 | 0.40 |
| Count to 3 | 1.00 | 0.94 | 0.52 |
| 3 steps ago | 1.00 | 0.80 | 0.10 |
| 5 steps ago | 1.00 | 0.57 | 0.00 |

Circuits hold **bits, not amounts**. A stored bit is as exact after 1,000 steps as after one; a stored amount misses by 0.18
at once and by 0.46 after 1,000 steps, where guessing would miss by about 0.6.

## On the GPU [#gpu]

`arlu/grid.py` steps many populations on frames at once. It agrees with `arlu/circuit.py` (checked by
`scripts/parity.py`) and calls it to draw, renew, and replace circuits.

| | Per run and step, 32 circuits |
|---|---|
| CPU, one core | 13 to 30 ms, by kind of core |
| GPU, 20 runs together | 0.33 ms |
| GPU, 60 or more | 0.28 ms |

## Limits [#limits]

- `xgoal` is learned late: 0.35 to 0.44 after 10,000 steps (0.46 to 0.54 when the leader also chose), 0.88 after 30,000.
  Since then 0.75 after 10,000, with [patient growth](/studies/population/diversity).
- Right at the start of a new problem the council is slightly behind in lives (−0.016 right in the first 1,000 steps).
- The council asks every circuit about every action: acting takes about 1.5 times as long.
- The GPU version has no kept copies and no shared answers.
- The principles were screened in temporary scripts on other seeds; only the results table is confirmed.

## Which principle next [#next]

| # | Principle | Test | If yes | If no |
|---|---|---|---|---|
| 1 | **Surprise replaces tolerance** | A cell counts an error only if it is large for itself | One cell for pools and circuits, no setting per question | Tolerance belongs to the task |
| 2 | **Leaders are worth following** (since tested: [no](/studies/population/diversity#principles)): circuits read the leader's answer | Life, hidden states, `xgoal` | Followers build on the leader, as they do on kept copies | Independence matters more |
| 3 | **A cell can hold its own value** | Stored amounts; `recall` | Fills the gap between one step and forever | Loops are enough |

## Reproduce [#reproduce]

`python scripts/recipe.py puzzles` (also `questions`, `joint`, `life`, `catch`) and `python scripts/act.py` run the module as it
is now. For catch use the GPU environment of the [guide](/guide#gpu).

---
title: Plan
description: "What comes next for the unit: a baseline that can be rerun, quicker growth, above all with a single run, reward as a forecast, then acting in four tiny worlds. How each step is done and judged."
---

# Plan

From 2026-12-25. [The unit](/models/unit) solves puzzles and forecasts scenes; the goal of this plan is to let it **act**. One gap
comes first: growth is slow, above all when there is only one unit. How the unit was built:
[finished plan](/archive/unit-plan).

## Steps [#steps]

| # | Step | Passes if | Runs on |
|---|---|---|---|
| 1 | **[Baseline](#baseline).** Every score of the unit from a saved command | The [score table](/overview#scores) is reproduced within 0.02 on new seeds, or corrected | Code: laptop. Runs: GPU |
| 2 | **[Quicker growth](#growth).** Compare with and without a part on the same step | See [pass marks](#marks) | Code and small checks: laptop. Rest: GPU |
| 3 | **[Reward as a forecast](#reward).** Decide how a node holds a value | It forecasts the reward of a fixed policy in `walk`, `trap` and `casino` | Laptop, small |
| 4 | **[Acting](#acting).** Four tiny worlds, one at a time | Within 0.05 of the circuit agent in each | GPU, or long CPU runs |

Step 1 is done; its scores judge the new growth.

## 1. Baseline [#baseline]

**Done 2026-12-26.** `python scripts/baseline.py` runs every score below and saves it with its command to
`results/unit/baseline.json`: 73 runs on new seeds, no failures.

| Score | In the docs before | Baseline | |
|---|---|---|---|
| 12 of 14 puzzles | 1.00 | 1.00, 3 seeds each | Holds |
| Majority | 0.92 | 0.90 (0.94, 0.82, 0.94) | Holds, but seeds differ widely |
| Mazes | 0.98 | **0.94**, 12 seeds | Corrected: 11 seeds at 0.94 to 0.99, one at 0.65 |
| Hold, delay 5, recall | 1.00 | 1.00, 12 seeds each | Holds |
| First of two tasks kept | 0.89 | **0.84**, 12 seeds | Corrected: 8 seeds at 1.00, four at 0.47 to 0.56 |
| Shapes, 1 / 8 steps | 0.725 / 0.244 | 0.731 / 0.246, 2 seeds | Holds |
| Shapes, scene setting | 0.748 / 0.278 | 0.753 / 0.278, 2 seeds | Holds |
| Graphs, 1 / 8 steps | 0.387 / 0.079 | 0.391 / 0.075, 2 seeds | Holds |
| Video, scene setting, overlap 1 / 10 steps | 0.543 / 0.097 | 0.551 / 0.108, 1 seed | Holds |
| Video, common setting, overlap 1 / 10 steps | Not given | 0.499 / 0.089, 2 seeds | New |
| Video, error after 10 steps, without / with making | 192 / 1,252 | 183 / 1,090, 1 seed | Same finding, now with a record |

**Still open before step 4:** why one maze seed in 12 fails, and why a first task is either kept or lost entirely.
The other old number for video with free making (2,478) was not rerun.

| Test | Guards |
|---|---|
| Without making, a step keeps the total of all values | Moving |
| A lesson for one node leaves the weights alone where nothing was asked | Learning from known truths only |
| The same seed gives the same result | Reruns |
| A part that is off changes nothing | Growth |
| A part that helps is kept, with 1 run and with 32 | Growth |

## 2. Quicker growth [#growth]

**The problem.** A part on trial works in a random half of the runs at each step. Every run is compared with its own usual error, so
steps with the part are set against *other* steps without it. That works with one run too, but steps differ in difficulty, and with
few runs it takes many of them to see a small gain. Rounds are judged better: the last round against the one before it, on
the **same** step.

> Corrected 2026-12-26: an earlier version of this page said that one run can never grow. That was a misreading of the code; a test showed it.

**The approach: judge every part the way rounds are judged.**

1. **Learn.** Each step a coin decides whether the part on trial is used. That version answers, learns and is remembered. So
   the weights stay used to working with and without it.
2. **Compare.** In the second half of a trial, the same step is also computed the other way, from the same memory and
   without learning. The gain is the error without the part minus the error with it.
3. **Decide.** As today: the part stays if the mean gain is above two standard errors, twice in a row. If not, twice as many
   parts are tried, then trials twice as long.

With several runs, the gain of a step is the mean over runs. So one rule serves one run or many, and could replace both of
today's rules.

### Why this one [#why]

`python scripts/one_run.py`, 2026-12-25: one stream, one simple reader, a chain of copies on trial by today's schedule, 40 seeds,
3,000 steps, up to 30% wrong truths, in waves.

| Compare the part with | No copy needed: none kept | 3 copies needed: grown | Median step |
|---|---|---|---|
| Other steps, taking turns (today) | 40 of 40 | 40 of 40 | 600 |
| **The same step, both ways** | 40 of 40 | **40 of 40** | **250** |

- Without wrong truths, both rules take 200 steps, and the same-step rule kept a needless copy in 1 of 40 runs.
- It also kept fewer copies: 4.1 on average against 4.8, where 3 are needed.
- The same idea already grew copies on one stream in an earlier [study](/studies/cell/composition#memory), 36 of 36.
- **This is a check of the rule, not of the unit.** The reader has one layer and no neighbors, levels or rounds.

### In the code [#code]

| Where | Change |
|---|---|
| `Trial` (`scripts/flow.py`) | `judge` takes the gain of each step instead of the errors of all runs |
| `Unit.judge`, `Unit.use` (`scripts/unit.py`) | Compute the step the other way, for one kind of part at a time: levels, copies and making take turns |
| `Layer.step` | Must be able to answer without changing memory or the tape that learning reads |
| `Layer.deepen` | Goes, if rounds can use the same `Trial` |

The earlier scene model shares `Trial`, so the new rule gets a class of its own until it has passed.

### Pass marks [#marks]

| Test | Passes if | Where |
|---|---|---|
| Recall and delay 5, **one run** | Solved (0.95) on 10 of 12 seeds, and in fewer steps than with today's rule | Laptop, plugged in |
| One small puzzle that needs making, one run | Making is added on every seed | Laptop, plugged in |
| No memory needed, one run | At most one copy kept, on 10 of 12 seeds | Laptop, plugged in |
| Many runs: puzzles, shapes, graphs | Within 0.02 of today's growth, no useless parts on shapes | GPU |
| Making on graphs | Added on 3 of 4 seeds within 900 steps (1 of 4 today) | GPU |
| Time | At most 25% more | GPU |

### What could go wrong [#risks]

| Risk | Answer |
|---|---|
| Errors of neighboring steps are alike, so luck looks like proof | Average the gain over blocks of steps before judging |
| A part pays only after it has learned for a while, as making does on graphs | A sharper comparison doesn't speed up learning. If it stays late: keep a failed trial's weights and shorten the wait |
| A part helps one step ahead and hurts later, as making does on video | Not solved here. Judge some gains on a short blind forecast, if it shows up in acting |
| Memory comes from the version that was used | The comparison sees one step only. Copies are kept up to date either way |
| With one run, learning itself may be too slow or noisy | Then growth isn't the limit. Check first with all parts on |

If the unit with all parts on can't learn from one run, the fallback is to let agents learn as a **group with shared weights**, and to say so.

## 3. Reward as a forecast [#reward]

Two things in the unit don't fit rewards yet.

| Obstacle | Proposal |
|---|---|
| The error, truth × log(forecast) − forecast, needs amounts of 0 or more; `trap`, `goal` and `casino` punish | Two colors, "good" and "bad", scaled by their running range; the value is the difference |
| Puzzle answers are cut down to the leading one | Values stay shares, never the leading answer |

A reward node hears the action and answers "how much good and bad follows?": the reward plus 0.9 × its best forecast for the next
frame, as in the [circuit agent](/studies/agent/act). First test: forecast rewards while a fixed policy acts, so that learning to
forecast and learning to act don't fail together.

## 4. Acting [#acting]

One world at a time, each for one ability; the next only after the last has passed.

| World | Tests | Circuit agent to beat |
|---|---|---|
| `walk` | Reward that comes later | 0.92 |
| `trap` | Punishment | 0.86 |
| `cue` | Memory, so growth | 0.83 |
| `swap` | Change without notice: forgetting, and a learning rate that has fallen | 0.89 |

The scores are from `results/agent/act.json`, all parts, last quarter of 10,000 steps; 1 is a perfect policy, about 0.9 the ceiling with random moves. Use the same
steps and number of agents, each with its own life.

**`swap` decides.** If the unit can't get close in these four, go back to separate models for scenes and puzzles instead of adding parts.

## Working light [#light]

| On the laptop | On the GPU machine |
|---|---|
| Code, docs, tests of a few seconds, `one_run.py` | Everything with "GPU" above |
| One process, one thread; single-run checks only when plugged in | Several seeds, suites, scenes |

## Not now [#later]

| Waiting | Until |
|---|---|
| Digits, spoken digits, citations in the unit | Step 4 |
| Dashboard of the unit | Step 2, when growth is settled |
| One learning rule for scenes and puzzles | `swap` shows what acting needs |
| Speed | It holds up a step |

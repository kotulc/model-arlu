---
title: Plan
description: "What comes next for the unit: reward as a forecast, then acting in four tiny worlds. How each step is done and judged."
---

# Plan

[The unit](/models/unit) solves puzzles and forecasts scenes. The goal of this plan is to let it **act**.

## Steps [#steps]

| # | Step | Passes if |
|---|---|---|
| Done | Building the unit | [Finished plan](/archive/unit-plan) |
| Done | A baseline that can be rerun, and quicker growth | [Results](/archive/growth-plan) |
| Done | [Speed](#speed): a full check in minutes, not hours | Same scores within 0.02 |
| 1 | **[Reward as a forecast](#reward).** Decide how a node holds a value | It forecasts the reward of a fixed policy in `walk`, `trap` and `casino` |
| 2 | **[Acting](#acting).** Four tiny worlds, one at a time | Within 0.05 of the circuit agent in each |

## Speed [#speed]

**Done 2026-12-27.** Times on a MacBook Air (M4, no fan); they vary up to twofold with what else is running.

| | Before | Now |
|---|---|---|
| Full check | 73 runs, about 1 h 50 min | **21 runs, 13 min** |
| Quick check (`--quick`) | None | About 1.5 min |
| One step on shapes, every part in use | 755 ms | **236 ms** |
| One step on shapes, no part added | 205 ms | 133 ms |
| One step on video | 727 ms | 584 ms |
| Forgetting test, 32 models | 276 s | 109 s |

Part of the shorter full check is a smaller one: the separate scene setting is no longer run, and shapes, graphs and video are run once instead of twice, with 4 models each.

| What made it faster | |
|---|---|
| Seeds learn side by side in one run | Each is still a model of its own, with its own rate, growth and stop |
| Inputs that stay the same in all rounds are read and taught once a step | |
| All rounds are taught together, in portions that fit in memory | `--batch` |
| One map for moving, making and doubting, instead of three | Same scores: mazes 0.965 against 0.957, majority 0.996 against 0.993 (4 seeds) |
| Puzzles run on the CPU cores, the GPU only runs scenes | Small graphs are as fast there, mazes 2.5 times slower, but those cores were idle |
| Growth rests after a round of failed trials | `--rest` |
| Products written the way Apple GPUs like them | [Guide](/guide#apple) |

**What is slow now:** the three scenes, 4 to 5 minutes each, one after another on the GPU. Video gained least per step.

## 1. Reward as a forecast [#reward]

Two things in the unit don't fit rewards yet.

| Obstacle | Proposal |
|---|---|
| The error, truth × log(forecast) − forecast, needs amounts of 0 or more; `trap`, `goal` and `casino` punish | Two colors, "good" and "bad", scaled by their running range; the value is the difference |
| Puzzle answers are cut down to the leading one | Values stay shares, never the leading answer |

A reward node hears the action and answers "how much good and bad follows?": the reward plus 0.9 × its best forecast for the next
frame, as in the [circuit agent](/studies/agent/act). First test: forecast rewards while a fixed policy acts, so that learning to
forecast and learning to act don't fail together.

## 2. Acting [#acting]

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

## Open [#later]

| Waiting | Until |
|---|---|
| Making values on graphs, which growth [finds too late](/models/unit#late) | Acting shows whether it matters |
| One growth rule instead of two: today's needs many runs, `--same 1` also works with one | Acting with single lives needs it |
| Longer rows of tasks, to test [forgetting](/archive/growth-plan#keep) | Before `swap` |
| Digits, spoken digits, citations in the unit; its dashboard | Step 2 |
| One learning rule for scenes and puzzles | `swap` shows what acting needs |

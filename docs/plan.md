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
| 1, mostly done | **[Reward as a forecast](#reward).** Decide how a node holds a value | It forecasts the reward of a fixed policy in `walk`, `trap` and `casino` |
| Done | **[Acting](#acting).** Four tiny worlds, one at a time | Within 0.05 of the circuit agent in each |
| 3, first target met | **[Atari](#atari).** 100,000 steps per game | Above DER, then SPR |
| 4, next | **[One model](#one):** the mind's learning in cells that share one rule | The four steps of the [vision](/vision#next) |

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

**Mostly done 2026-12-27:** [study](/studies/cell/reward). The unit needs no new part. A reward node starts with neutral ink and answers in three
colors, good, bad and the rest; its shares are the mean good and bad to come.

| World | Value explained, 24 new lives, 10,000 steps | Mark: 0.95, no life below 0.90 |
|---|---|---|
| `walk` | 0.982, worst 0.97 | Passed |
| `trap` | 0.970, worst 0.94 | Passed |
| `casino` | 0.932, worst 0.85; a table told the exact place: 0.963, worst 0.84 | **Missed**, mostly by luck; 0.952 after 20,000 steps |

`casino` is not one of the four worlds of step 2, so acting can start. The setting still differs from the common one: a constant learning rate,
a smaller padding in the error, one round, one remembered change.

## 2. Acting [#acting]

One world at a time, each for one ability; the next only after the last has passed.

| World | Tests | Circuit agent to beat |
|---|---|---|
| `walk` | Reward that comes later | 0.92 |
| `trap` | Punishment | 0.86 |
| `cue` | Memory, so growth | 0.83 |
| `swap` | Change without notice: forgetting, and a learning rate that has fallen | 0.89 |

**Done 2026-12-28.** Last quarter of 10,000 steps:

| World | Unit, old rule | **Unit, rule of the core** | [Mind](/models/mind) | Circuit agent |
|---|---|---|---|---|
| `walk` | 0.93 | **0.96** | 0.95 | 0.92 |
| `trap` | 0.86 | **0.91** | 0.89 | 0.86 |
| `cue` | Not tested | **0.88** | 0.86 | 0.83 |
| `swap` | 0.34, failed | **0.93** | 0.89 | 0.89 |

The old rule averaged its weights, too slow for `swap`. The [core's rule](/studies/agent/core#core) lets traces carry credit back, and rare inputs move further (`scripts/unit_acts.py`).
Over all 14 worlds the unit gets 0.78; it fails `xgoal` (0.05) and `recall` (0.18), which the mind learns. The unit and the mind make 5% random moves, the circuit agent 10%.

The scores are from `results/agent/act.json`, all parts, last quarter of 10,000 steps; 1 is a perfect policy, about 0.9 the ceiling with random moves. Use the same
steps and number of agents, each with its own life.

Two things change against step 1: the truth takes the *best* next action, which favors lucky errors, and the unit's own moves decide what it sees.
Moves are random now and then, and kept up for a while, as in the circuit agent.

**`swap` decides.** If the unit can't get close in these four, go back to separate models for scenes and puzzles instead of adding parts.

## 3. Atari [#atari]

**Target met 2026-12-28:** [the mind](/models/mind#atari) is ahead of the deep Q-learner DER on Atari 100k, median 0.31 against 0.16, with [horizons](/models/mind#horizons) and better [exploring](/models/mind#exploring). The lead is modest.

| Next | Why |
|---|---|
| Games that hardly start: DemonAttack, Seaquest, Frostbite, PrivateEye | They hold the median down |
| Learning more from each experience | [Three times the experience](/models/mind#limits) helps, three times the practice doesn't |
| Steadier lives | Pong ends anywhere from -17 to 5 |
| What the inputs leave out | On recorded games [neither depth nor the step rule](/models/mind#atari-growth) was the limit |
| The next mark: SPR, median 0.42 | The strongest of the simple published methods |

**Load:** the laptop has no fan. Long runs with all cores only with the lid open.

## 4. One model [#one]

**Growth moved into the mind on 2026-12-29:** it [grows its own inputs](/models/mind#growth) and no longer needs hand-made pairs in the tiny worlds.

The unit has the form of a [cellular automaton](/vision), the mind has the quick learning. Join them: one cell per place, one shared rule, practice from memory.

| Step | State, 2026-12-29 |
|---|---|
| Small games from places alone | **Done** with [cells that talk](/models/mind#cells): 0.80, against 0.77 with hand-made distances |
| Atari from places alone | Level with hand-made distances, and slightly ahead with a landmark and [rough distances](/models/mind#cells): median 0.31 against 0.25. SPR is still ahead in 16 of 26 games |
| Puzzles of memory and logic | **Mostly done** 2026-12-30: [mean 0.991](/models/mind#puzzles) on twelve, `count 3` at 0.90 |
| Mazes | **Done** 2026-12-30: [0.98](/models/mind#together), and the rule carries over to larger ones |
| Growth that suits both rule 110 and mazes | **Done** 2026-12-31: [strong evidence only](/models/mind#bar). Puzzles still need guesses |
| Majority and scenes, within 0.02 of today's scores | Open |

## Open [#later]

| Waiting | Until |
|---|---|
| Making values on graphs, which growth [finds too late](/models/unit#late) | Acting shows whether it matters |
| One growth rule instead of two: today's needs many runs, `--same 1` also works with one | Acting with single lives needs it |
| Longer rows of tasks, to test [forgetting](/archive/growth-plan#keep) | Before `swap` |
| Digits, spoken digits, citations in the unit; its dashboard | Step 2 |
| Whether scenes and puzzles would do with the smaller padding (`--floor`) that rewards need | A free quarter of an hour |
| One learning rule for scenes and puzzles | `swap` shows what acting needs |

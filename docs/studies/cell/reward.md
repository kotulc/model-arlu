---
title: Reward as a forecast
description: "The unit forecasts how much good and how much bad follows each action, from one life, with its own learning rule. It explains 98% and 97% of the value in two tiny worlds; in the one ruled by luck 93%, where a table told the exact place gets 96%."
date: 2026-12-27
level: Cell
tags: [value, unit, reward]
---

# Reward as a forecast

Step 1 of the [plan](/plan#reward): before [the unit](/models/unit) acts, can it tell what an action is worth?
Code: `scripts/rewards.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Does the unit need a new part for rewards? | No. A node starts with neutral ink and answers in three colors: good, bad and the rest. Its error is lowest where the shares are the *mean* of the truths |
| Does it learn values from one life? | Yes in `walk` and `trap`. In `casino`, where one side is pure luck, it falls just short of the mark in 10,000 steps |
| What stood in the way? | Three things that don't matter in scenes and puzzles: a padding in the error, truths taken from the newest weights, and a moving scale |

## Test [#test]

- **Worlds:** three of the [tiny worlds](/studies/agent/act#worlds). `walk` pays at the far end, `trap` punishes next door and pays further away,
  `casino` pays plus or minus 1 by luck on the left, and a sure 0.5 on the right.
- **Policy, fixed:** left 25%, right 50%, stay 25%.
- **Model:** three nodes, one per action. Each sees the frame (14 noisy numbers) and which action it stands for.
- **Truth:** only for the action that was done: the reward, plus 0.9 × what the node of the next action says.
- **Lives:** 24 per world, each a model of its own that learns from its one stream. Nothing is shared or replayed.
- **Score:** share of the variation of the *exact* value (good minus bad, computed from the world's rules) that is explained, with learning off.
- **Pass mark, set before the first run:** 0.95 on average, no life below 0.90, after 10,000 steps.

## Results [#results]

Seeds not used for choosing anything. The table is told the exact place, so it shows what is possible.

| World | Unit, 2,500 steps | **Unit, 10,000 steps** | Worst life | Table, 10,000 steps | Worst life | Passed |
|---|---|---|---|---|---|---|
| `walk` | 0.92 | **0.982** | 0.97 | 0.986 | 0.95 | Yes |
| `trap` | 0.89 | **0.970** | 0.94 | 0.993 | 0.97 | Yes |
| `casino` | 0.83 | **0.932** | 0.85 | 0.963 | 0.84 | **No** |
| `casino`, 20,000 steps | | 0.952 | 0.87 | 0.986 | 0.94 | Average only |

## What it took [#needs]

Each fix taken away, on 24 lives of another seed (raw output in `results/reward/earlier/`, from a slightly earlier version with separate inputs per action):

| Without | `walk` | `trap` | `casino` | Why |
|---|---|---|---|---|
| **Everything on** | 0.981 | 0.975 | 0.921 | |
| A small padding in the error (`--floor 1e-4` instead of 0.01) | 0.966 | 0.964 | 0.779 | 0.01 is taken off every share. Value passes through its own forecast about ten times, so small amounts die out: "bad" alone falls from 0.84 to 0.06 |
| Truths and answers from averaged maps (`--steady 1`) | 0.885 | 0.768 | 0.456 | The newest maps jump with every lucky or unlucky step, and that becomes the next truth |
| A slowly fading scale (`--forget 1e-4` instead of 1e-3) | 0.979 | 0.970 | 0.829 | Forecasts are shares of the largest amount met. If that moves, all of them do: one life had every value 27% too low |
| A constant learning rate (`--pace 0`) | 0.949 | 0.971 | 0.910 | Luck looks like a stall, so the rate falls too early. A small effect |

**Tried and dropped,** no gain (the last three were only tried early, before the first two fixes): separate weights for each action, starting out expecting nothing, three times the features, smaller learning steps, all 8 rounds.
Six remembered changes instead of one are worse here (`casino` 0.83 against 0.90): they are mostly noise.

## Limits [#limits]

- **The setting is not the common one:** no falling rate, a smaller padding, one round, one remembered change. Whether scenes and puzzles would do with the
  smaller padding is not tested.
- **Growth is off,** and these worlds need no memory.
- **The policy is fixed.** Once the unit acts on its own values, they change what it sees. A best action also favors lucky errors, which an average doesn't.
- In these worlds "right" is nearly always the best action, so knowing it (0.96 to 1.00 of the time) proves little.
- Three worlds, one policy.

## Reproduce [#reproduce]

`python scripts/rewards.py --seed 8000` takes 1 to 2 minutes on a laptop; `--table 1` runs the table. Results: `results/reward/`.

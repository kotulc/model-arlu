---
title: A minimal core
description: "The unit's learning rule cut down to one node learns 13 of 14 tiny worlds from one life each, and five small pixel games. On Atari it beats random play in 13 of 14 games, at about half the score of a simple deep Q-learner."
date: 2026-12-28
level: Agent
tags: [reward, traces, curiosity, world model, evolution, atari]
---

# A minimal core

> **Overtaken the same day** by [the mind](/models/mind), which practices from memory. The script `quick.py` named below is now `mind.py` with `adapters.py`; its old form is in the git history (`104366f`).

Step 2 of the [plan](/plan#acting): the unit acts. And how little is needed for it, from tiny worlds to Atari?
Code: `scripts/play.py` (the full unit), `scripts/core.py` (the core), `scripts/games.py`, `scripts/quick.py` and `scripts/atari.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can the full [unit](/models/unit) act? | Yes in `walk` (0.93) and `trap` (0.86), as well as the circuit agent. Not in `swap` (0.34): it averages too slowly |
| How little does it take? | One node, one hidden layer, one local error, every step seen once: 0.87 over the 14 tiny worlds, in 15 seconds |
| Does the same rule play from pixels? | Yes, in five small games, once it is told what is where *relative to what* |
| Policy, value or world model? | One forecast gives value and policy. A world model on top speeds up learning most: 0.46 → 0.65 after 2,500 steps |
| Evolution? | A small gain (0.46 → 0.47 to 0.50), far less than practicing in the head |
| Atari? | Above random play in 13 of 14 games after 100,000 steps, but only about half the score of a simple deep Q-learner. **Not solved** |

## The core [#core]

For each action it forecasts which share of the most it ever met will follow: **good**, **bad**, **news** or nothing. It does what promises most.

| Part | What it does | Tiny worlds without it | Games without it |
|---|---|---|---|
| All parts | | **0.870** | **0.602** |
| Traces | Inputs that were on lately also learn from what happens now | 0.792 | 0.580 |
| Rare inputs move further | Each input's step is divided by how often it is on | 0.820 | 0.357 |
| Curiosity | Surprise beyond the usual counts as good | 0.868 | 0.473 |
| Hidden layer | 48 features that learn | 0.764 | 0.603 |
| Pairs | What is where relative to what, now and a step ago | Not used | 0.320 |

0 is random play (nothing earned, in the tiny worlds) and 1 a perfect or hand-written player. Last quarter of 10,000 steps with 24 lives, or 5,000 steps with 8 lives. Lives share nothing.

- **Against the circuit agent:** it makes 10% random moves, the core 5%. With 10% the core gets 0.844, the circuit agent 0.822: level, or slightly ahead.
- **The open world is `recall`:** 0.12. After 30,000 steps 0.70, and 0.48 without curiosity.
- **Not needed:** averaged weights, a stored replay, features added on surprise, a hopeful start.

## World model and evolution [#world]

After 2,500 steps, 16 lives, no hidden layer.

| | Games, mean |
|---|---|
| Core alone | 0.458 |
| Best lives copied over the worst every 500 steps | 0.470 |
| The same, with traits drawn at random | 0.495 |
| **Practice, 3 steps ahead in the learned world model** | **0.649** |
| Practice in a copy of the real game: what a perfect model would give | 0.746 |

- The world model is a table: what a place shows next, given what is around it. One table for all places, so it is of use after a few hundred steps.
- Copying lives breaks "lives share nothing"; practice does not. **Practice is the better way to learn fast.**

## Atari [#atari]

The screen becomes 21 x 21 cells in 4 colors. An action lasts 4 frames, and a quarter of the time the last one is repeated. Only what is on is read and taught (`quick.py`),
which makes a step about 100 times faster.

### Benchmark: 100,000 steps [#benchmark]

The common test for learning fast. 0 is random play, 1 a person. The core: 3 lives per game, new seeds, points in the last quarter of its games, *while learning*.
The other columns are published scores ([SPR paper, table 4](https://arxiv.org/abs/2007.05929)).

| Games | | **Core** | DER | SimPLe | SPR |
|---|---|---|---|---|---|
| 6 used for choosing settings | Median | 0.06 | 0.04 | 0.72 | 0.68 |
| **8 held back** | **Median** | **0.10** | 0.23 | 0.30 | 0.88 |
| All 14 | Median | 0.08 | 0.18 | 0.55 | 0.75 |
| All 14 | Mean | 0.22 | 0.40 | 0.72 | 0.95 |

**Above random play in 13 of 14 games, but only about half of DER**, a deep Q-learner tuned for few steps, and far below newer ones. It beats DER in 6 of 14.
The comparison is rough: the core is scored while learning, with 5% random moves and repeated actions. What it has going for it: a game takes about a minute on one CPU core, with no replay and no deep network.

| Game | Random | **Core** | DER | Person |
|---|---|---|---|---|
| Freeway | 0 | 17.9 | 27.9 | 29.6 |
| Krull | 1,598 | 3,185 | 2,852 | 2,666 |
| Asterix | 210 | 568 | 471 | 8,503 |
| Pong | -20.7 | -18.2 | -19.3 | 14.6 |
| Breakout | 1.7 | 2.3 | 1.9 | 30.5 |
| Boxing | 0.1 | 0.4 | 0.2 | 12.1 |
| Assault, held back | 222 | 403 | 431 | 742 |
| Qbert, held back | 164 | 482 | 1,153 | 13,455 |
| Kangaroo, held back | 52 | 226 | 779 | 3,035 |
| Crazy Climber, held back | 10,781 | 14,442 | 16,185 | 35,829 |
| Road Runner, held back | 12 | 785 | 9,600 | 7,845 |
| James Bond, held back | 29 | 19 | 302 | 303 |
| Gopher, held back | 258 | 487 | 350 | 2,413 |
| Ms Pacman, held back | 307 | 955 | 1,204 | 6,952 |

### What helps [#helps]

40,000 steps, 3 lives, the six games used for choosing. Differences between single games are often luck.

| Try | Median | Mean | Verdict |
|---|---|---|---|
| Plain | 0.04 | 0.26 | |
| Learning from the move that was made (Sarsa) | 0.14 | 0.35 | Mostly one lucky Boxing life; Freeway fails in 1 of 3 lives. Not taken |
| A quarter of the step | 0.08 | 0.18 | Freeway fails in 2 of 3 lives |
| Both | 0.02 | 0.12 | Worse |
| **Practice, 3 steps ahead, in a copy of the real game** | **0.18** | **0.35** | Better in Pong, Asterix and Boxing, worse in Freeway and Krull |

The last row is not allowed in the benchmark. It shows what a *perfect* world model could give at best with this kind of practice: something, but not the missing factor of ten.

### Earlier tries [#earlier]

1 to 3 lives; logs not kept, so these are directions only.

| Finding | Evidence |
|---|---|
| **Curiosity makes Freeway possible** | 17 points a game with it, 0 without (60,000 steps, 2 lives) |
| A step that never shrinks wears learning down | Freeway falls from 24 to 11-18 points |
| Shrinking too early stops learning | At 300,000 steps: Breakout 4.1 against 3.0 points, Pong -16.8 against -18.4, with later shrinking and more foresight, changed together |
| Punishing lost lives backfires | In Breakout it stops serving |
| No clear gain | Coarser distances further away; stick and button learned apart; things instead of cells (Freeway fails); inputs for two things at once, picked at random |

## Next [#next]

1. Traces and the step for rare inputs in the unit itself, so that there is one model again.
2. Better features for Atari: the core has none that it learned itself, and neither smaller steps nor a perfect world model closes the gap.
3. Until then, no world model for Atari: it could give a moderate gain at most.

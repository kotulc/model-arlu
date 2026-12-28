---
title: A minimal core
description: "The unit's learning rule cut down to one node learns 13 of 14 tiny worlds from one life each, and five small pixel games. On Atari it learns Freeway and makes slow progress on Pong and Breakout."
date: 2026-12-28
level: Agent
tags: [reward, traces, curiosity, world model, evolution, atari]
---

# A minimal core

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
| Atari? | Freeway yes, 0 → about 22 points. Pong and Breakout only slowly. **Not solved** |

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
which makes a step about 100 times faster: 10,000 steps in about 3 seconds.

| Finding | Evidence |
|---|---|
| **Curiosity makes Freeway possible** | 17 points a game with it, 0 without (60,000 steps, 2 lives) |
| A step that never shrinks wears learning down | Freeway falls from 24 to 11–18 points; with a shrinking step it stays at about 22 |
| Shrinking too early stops learning | At 300,000 steps: Breakout 4.1 against 3.0 points, Pong -16.8 against -18.4, with later shrinking and more foresight, changed together |
| Punishing lost lives backfires | In Breakout it stops serving |
| Coarser distances further away, stick and button learned apart | No clear gain |
| Things instead of cells | No gain, and Freeway fails |

These are **first tries, with 1 to 3 lives, on the games they were chosen on.** The logs were not kept as result files. They point to directions and are no scores to quote.
Random play gets about -20.7 in Pong and 1.7 in Breakout; a person 14.6 and 30.5.

**Forecasts are the weak spot.** With about half of the moves random, the forecast and the return that follows go together at only 0.3 to 0.6 in Pong, Breakout, Asterix and Krull, and hardly at all in Boxing.

## Next [#next]

1. Is learning from the move that was made (Sarsa), or a smaller step, better on Atari? The test was interrupted.
2. The world model on Atari: it helped most in the small games.
3. Traces and the step for rare inputs in the unit itself, so that there is one model again.
4. A fixed set of Atari games, with others held back for the final score.

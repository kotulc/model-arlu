---
title: The mind
description: "One small model that learns to act: told which inputs are on, it learns the 14 tiny worlds, small pixel games and Atari with one setting. On Atari 100k it is ahead of the deep Q-learner DER, and behind newer methods."
---

# The mind

**The current model for acting**, `scripts/mind.py`, about 120 lines. The [unit](/models/unit) is still the model for scenes and puzzles.

## In short [#short]

| Question | Answer, 2026-12-28 |
|---|---|
| What is it? | One layer of weights, one local error, and a memory it practices from |
| Is it general? | The same code and setting learn tiny worlds, small games and Atari. Only the [adapter](#adapters) in front differs |
| Does it learn fast? | [Atari 100k](#atari): ahead of the deep Q-learner DER, median 0.22 against 0.16. Newer methods are well ahead: SPR 0.42 |
| What does it cost? | 1 to 8 minutes per game on one CPU core, no GPU |
| How new is it? | Not very. It is **Q-learning with one layer, replay and well-chosen inputs**. Its own parts are the forecast in shares, curiosity, and how it picks memories |

## How it works [#how]

| Part | What it does |
|---|---|
| **Input** | A list of which inputs are on. Nothing else reaches it, apart from the reward |
| **Forecast** | For each action, which share of the most it ever met will follow: good, bad, news, or nothing. It does what promises most |
| **News** | Surprise beyond the usual at this place counts as good. That makes it curious, and luck gets boring |
| **Memory** | It keeps every step: what was on, what it did, what came of it |
| **Practice** | After every step it goes through one stretch of 20 remembered steps, last one first. What each should have said: the reward, plus what the next one should have. The last one takes the best forecast of today |
| **Which memories** | As often from the last 100 steps as from the 1,000 before. So it gets over a world that changes |
| **Step size** | A tenth of the error, shared among the inputs that are on; rare ones move further |

## Adapters [#adapters]

An adapter turns what a world shows into inputs that are on or off (`scripts/adapters.py`). It belongs to the problem, not to the model.

| World | Inputs |
|---|---|
| Tiny worlds | Each signal is high, low or silent. What is on now, how long ago it was last on, and all twos of these |
| Games on a grid | What is where, and what is where relative to what, now and a step ago |
| Atari | The same for whole things (neighboring cells of a color) in 8 colors, plus "anything, whatever its color" |

**Far is coarser:** in space and in time, distances share an input the further away they are.

The adapters do real work: twos of inputs solve `xor`, "how long ago" solves `recall`. The model learns no inputs of its own.

## Results [#results]

### Tiny worlds and small games [#small]

8 new lives, 10,000 steps, last quarter; 1 is perfect, about 0.95 the ceiling with 5% random moves.

| | Mind, one setting for all | Mind, shorter foresight (`--gamma 0.9`) | [Core](/studies/agent/core) |
|---|---|---|---|
| 14 tiny worlds | 0.88 | **0.92** | 0.87 |
| `recall` | 0.88 | | 0.12 |
| `swap` | 0.89 | | 0.95 |
| 5 small games | 0.73 | **0.77** | 0.60 after 5,000 steps |

### Atari 100k [#atari]

100,000 steps per game, then ten games with nothing learned. 3 lives per game, new seeds. 0 is random play, 1 a person.
Other scores are published ones ([SPR paper, table 4](https://arxiv.org/abs/2007.05929)).

| Games | | **Mind** | DER | SPR |
|---|---|---|---|---|
| All 26 | Median | **0.22** (0.17 to 0.28) | 0.16 | 0.42 |
| | Mean | **0.41** (0.36 to 0.46) | 0.29 | 0.70 |
| | Better than DER in | **16 of 26** | | |
| 13 never tuned on | Median | **0.35** | 0.22 | |
| | Mean | 0.30 | **0.33** | |
| | Better than DER in | 6 of 13 | | |
| All but Krull | Mean | 0.27 | 0.25 | |

- In brackets: 95% range from drawing the lives anew. Each of the three runs alone has a median of 0.19 to 0.22.
- **A modest lead.** Krull carries much of the mean. On the games never tuned on, the median is better and the mean slightly worse.
- All 26 games end above random play; Krull and Freeway reach a person's score.
- The games never tuned on had been run once before, with an earlier version.

<details><summary>All 26 games (* never tuned on)</summary>

| Game | Random | **Mind** | DER | SPR | Person | Mind, 0 to 1 | DER, 0 to 1 |
|---|---|---|---|---|---|---|---|
| Krull | 1,598 | **5,777** | 2,852 | 3,689 | 2,666 | 3.91 | 1.17 |
| Freeway | 0.0 | **29.5** | 27.9 | 24.4 | 29.6 | 1.00 | 0.94 |
| KungFuMaster * | 258 | **14,260** | 14,346 | 13,193 | 22,736 | 0.62 | 0.63 |
| Gopher * | 258 | **1,503** | 350 | 715 | 2,412 | 0.58 | 0.04 |
| RoadRunner * | 11.5 | **4,357** | 9,600 | 14,220 | 7,845 | 0.55 | 1.22 |
| Jamesbond * | 29.0 | **173** | 302 | 365 | 303 | 0.53 | 1.00 |
| Kangaroo * | 52.0 | **1,320** | 779 | 3,276 | 3,035 | 0.43 | 0.24 |
| CrazyClimber * | 10,780 | **20,427** | 16,185 | 42,924 | 35,829 | 0.39 | 0.22 |
| Pong | -20.7 | **-7.7** | -19.3 | -5.9 | 14.6 | 0.37 | 0.04 |
| Assault * | 222 | **401** | 431 | 571 | 742 | 0.34 | 0.40 |
| Breakout | 1.7 | **10.7** | 1.9 | 17.1 | 30.5 | 0.31 | 0.01 |
| UpNDown | 533 | **3,283** | 2,877 | 28,138 | 11,693 | 0.25 | 0.21 |
| MsPacman * | 307 | **1,917** | 1,204 | 1,313 | 6,952 | 0.24 | 0.13 |
| Frostbite | 65.2 | **921** | 867 | 1,822 | 4,335 | 0.20 | 0.19 |
| BankHeist | 14.2 | **155** | 51.0 | 381 | 753 | 0.19 | 0.05 |
| Boxing | 0.1 | **1.8** | 0.2 | 35.8 | 12.1 | 0.14 | 0.01 |
| ChopperCommand * | 811 | **1,430** | 862 | 975 | 7,388 | 0.09 | 0.01 |
| Alien * | 228 | **812** | 740 | 802 | 7,128 | 0.08 | 0.07 |
| Asterix | 210 | **845** | 471 | 978 | 8,503 | 0.08 | 0.03 |
| Hero | 1,027 | **3,119** | 6,857 | 7,019 | 30,826 | 0.07 | 0.20 |
| Amidar | 5.8 | **98.8** | 189 | 176 | 1,720 | 0.05 | 0.11 |
| BattleZone * | 2,360 | **4,167** | 10,125 | 16,651 | 37,188 | 0.05 | 0.22 |
| Qbert * | 164 | **683** | 1,153 | 669 | 13,455 | 0.04 | 0.07 |
| DemonAttack | 152 | **195** | 508 | 545 | 1,971 | 0.02 | 0.20 |
| Seaquest | 68.4 | **391** | 354 | 583 | 42,055 | 0.01 | 0.01 |
| PrivateEye * | 24.9 | **90.5** | 97.8 | 124 | 69,571 | 0.00 | 0.00 |

</details>

## What made the difference [#difference]

| Change | Effect |
|---|---|
| **Practice from memory with small steps**, instead of learning from each step once | The largest by far. Pong: from -17 after 300,000 steps to -7 per 1,000 steps after 20,000 |
| Shares of the largest reward sum met, instead of a guessed bound | Up from the bottom 14% of the scale: mean 0.34 → 0.39 at 20,000 steps |
| Recent memories more often | `swap` 0.49 → 0.87, `hidden` 0.68 → 0.94; Atari 0.38 → 0.47 at 25,000 steps |
| Whole things and "anything" as inputs | BankHeist 0 → 0.19, Freeway 0.75 → 1.00; Boxing got worse, 0.66 → 0.14 |
| Looking 20 steps ahead without checking each move | Same scores, practice 4 to 6 times faster |

**A measurement showed the way:** from the same inputs, the best linear reader forecast Pong's coming reward with a correlation of 0.89 after 6,000 steps. So the inputs were good, and the learner was not.

**No effect worth keeping:** more practice per step (but all three Pong lives then win), other foresight, linear forecasts instead of shares, counting a lost life as an end, finer cells.

## Weak spots [#weak]

| Weakness | Detail |
|---|---|
| Games that hardly start | DemonAttack 0.02, Seaquest 0.01, Qbert 0.04, PrivateEye 0.00 |
| Lives differ a lot | Pong: -10.8, 4.6 and -17.0 points |
| It learns no inputs | What the adapter doesn't offer can't be learned |
| Memory grows | It keeps every step |

Run it: `python scripts/live.py` (tiny worlds and games, under a minute), `--in Pong Boxing --steps 99400`, `--in atari --steps 99400` (about 40 minutes).
Records: `results/mind/`.

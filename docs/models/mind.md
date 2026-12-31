---
title: The mind
description: "One small model that learns to act and grows the inputs it misses: it learns tiny worlds, small pixel games and Atari with one setting. On Atari 100k it is ahead of the deep Q-learner DER, and behind newer methods."
---

# The mind

**The current model for acting**, `scripts/mind.py`, about 270 lines. The [unit](/models/unit) is still the model for scenes and puzzles.

## In short [#short]

| Question | Answer, 2026-12-28 |
|---|---|
| What is it? | A layer of weights that grows deeper inputs where it keeps failing, one local error, and a memory it practices from |
| Is it general? | The same code and setting learn tiny worlds, small games and Atari. Only the [adapter](#adapters) in front differs |
| Does it learn fast? | [Atari 100k](#atari): ahead of the deep Q-learner DER, median 0.31 against 0.16. Newer methods are well ahead: SPR 0.42 |
| What does it cost? | 1 to 8 minutes per game on one CPU core, no GPU |
| How new is it? | Not very. It is **Q-learning with replay**. Growing inputs from errors and forecasting at several horizons are known ideas too ([below](#growth)). Its own parts are how these are joined, the forecast in shares, curiosity, and how it picks memories |

## How it works [#how]

| Part | What it does |
|---|---|
| **Input** | A list of which inputs are on. Nothing else reaches it, apart from the reward |
| **Forecast** | For each action, which share of the most it ever met will follow: good, bad, news, or nothing. It does what promises most |
| **Horizons** | It forecasts at three: what comes at once, what looking about 5 steps ahead adds, and what looking about 20 ahead adds. [Why](#horizons) |
| **Growth** | Where two inputs keep being wrong together, it grows a new one. [How](#growth) |
| **News** | Surprise beyond the usual at this place counts as good. That makes it curious, and luck gets boring |
| **Memory** | It keeps every step: what was on, what it did, what came of it |
| **Practice** | After every step it goes through one stretch of 20 remembered steps, last one first. What each should have said: the reward, plus what the next one should have. The last one takes the best forecast of today |
| **Which memories** | As often from the last 100 steps as from the 1,000 before. So it gets over a world that changes |
| **Step size** | A tenth of the error, shared among the inputs that are on; rare ones move further |

## Exploring [#exploring]

**Added 2026-12-29.** Some Freeway lives never met a first reward. News came only from surprises about *reward*, so without any there was nothing to be curious about.

| Change | |
|---|---|
| **Whims of any length** | A random move lasts 1 to 10 steps as often as 10 to 100. The share of random steps stays at about 5% |
| **Newness is news** | Inputs that were rarely on count as news, reward or not; it fades as they become common |

| | Before | Now |
|---|---|---|
| Freeway lives that end above 0, of 3 per run | 2 | **3**, in each of three settings tried |
| Places seen in an empty corridor of 300, in 3,000 steps | 87, without newness | **194** |
| 14 tiny worlds (6 lives) | 0.92 | **0.96** |

The gain in the tiny worlds is partly a smaller cost: a long wrong move against a wall costs less than many short ones.

## Adapters [#adapters]

An adapter turns what a world shows into inputs that are on or off (`scripts/adapters.py`). It belongs to the problem, not to the model.

| World | Inputs |
|---|---|
| Tiny worlds | Each signal is high, low or silent. What is on now, and how long ago it was last on |
| Games on a grid | What is where, now and a step ago. The rest comes from [cells that talk](#cells) |
| Atari | The same for whole things (neighboring cells of a color) in 8 colors, plus "anything, whatever its color" |

**Far is coarser:** in space and in time, distances share an input the further away they are.

The adapters still do real work: "how long ago" solves `recall`, and on Atari they cut the screen into things.

## Cells that talk [#cells]

**Added 2026-12-29** (`scripts/cells.py`). A cell at every place, all with the same rule and the same weights. No distances are given and no cell knows where it is.

| Step | |
|---|---|
| **See** | What is on it now, and what was a step ago |
| **Talk** | Each round it takes from its neighbors: of every kind of thing, the nearest anyone heard of, and how far. Walls are heard of like things |
| **Say** | Every cell with something on it votes for the moves by what it heard. The votes are added up |

Small games, 8 lives each:

| Rounds of talk | Mean of 5 games | `chase` |
|---|---|---|
| Hand-made distances | 0.77 | 0.60 |
| **9** | **0.80** | 0.72 |
| 6 | 0.77 | 0.68 |
| 3 | 0.71 | 0.35 |
| 1 | 0.57 | 0.07 |
| 0, silent | 0.10 | -0.01 |

**What it learns mostly carries over to a larger field.** Played on 20 × 20 without new learning (`scripts/larger.py`, 6 lives):

| | Learned on 10 × 10 | Learned on 20 × 20 |
|---|---|---|
| `catch` | 0.38 | 0.33 |
| `avoid` | 0.97 | 0.94 |
| `chase` | 0.10 | 0.03 |
| `breakout` | 0.33 | 0.46 |

`breakout` is shaky: on 14 × 14 the same lives get only 0.09, where lives that learned there get 0.44. `chase` is hardly learned at all on 20 × 20.

On Atari, neighboring cells of one color act as one, and what they hear is worked out directly instead of in rounds. They also pass on which way they move. All 26 games, same seeds:

| | Mean | Median | Better than SPR in |
|---|---|---|---|
| Hand-made distances | 0.44 (0.40 to 0.48) | 0.25 (0.21 to 0.34) | 9 of 26 |
| Talking cells | 0.43 (0.36 to 0.52) | 0.21 (0.18 to 0.26) | 9 of 26 |
| With a landmark | 0.52 (0.48 to 0.55) | 0.26 (0.18 to 0.31) | 10 of 26 |
| **With rough distances too** (kept) | 0.48 (0.44 to 0.52) | **0.31** (0.23 to 0.35) | 10 of 26 |

**The landmark:** every cell also hears exactly where it is from one corner of the field (`--place 1`). It belongs to Atari's adapter, not to the cell: what is learned from it doesn't carry over to other sizes. **It raises the mean through a few games with high scores; game by game it is a coin toss**, better in 14 and worse in 12.

**Rough distances:** a cell hears each distance twice, exactly and roughly ("near, to the left"), so that one experience teaches something about many like it (`--rough 1`). While learning, the reward per step is better in 17 games and worse in 9, by 0.48 standard deviations on average with an error of 0.22. On 14 games with other seeds it is 0.18 ± 0.18; a first estimate of 0.46 there came from three lucky lives.

Without the landmark, against hand-made distances:

- **Better where things meet things:** Breakout 0.24 → 0.76, Boxing 0.45 → 0.89, DemonAttack 0.02 → 0.18, Krull 2.35 → 3.21.
- **Worse where place matters:** RoadRunner 2.07 → 0.82, BankHeist 0.41 → 0.22, MsPacman 0.34 → 0.19. A cell knows only roughly how far the walls are. The landmark brought RoadRunner (2.37), BankHeist (0.39) and MsPacman (0.31) back. Pong fell too, 0.58 → 0.19; its lives differ a lot.
- With 3 lives, a single game's difference can be luck.

**Tried on top, nothing kept.** Twelve games, 50,000 steps, 3 lives. Krull alone moves the mean by up to 0.09, so the gain while learning says more:

| | Mean | Median | Gain while learning, in standard deviations |
|---|---|---|---|
| Talking cells | 0.34 | 0.18 | 0 |
| Also how far the edges of things are apart | 0.45 | 0.24 | 0.04 |
| Wide stretches of one color are ground, not things | 0.38 | 0.19 | -0.14 |
| 12 colors instead of 8 | 0.44 | 0.24 | 0.22 |
| Cells pass on whether they expect good or bad | 0.41 | 0.21 | -0.03 |
| Cells pass on which move they want | 0.30 | 0.17 | -0.47 |

The last two are the first try at depth by talking about what was learned.

## Growth [#growth]

**Added 2026-12-29.** The model starts with one layer on simple inputs and grows deeper only where it keeps failing.

| Step | |
|---|---|
| **Collect** | For every two inputs on together, it adds up what was wrong. Chance errors cancel out; if they keep pointing the same way, the two need an input of their own |
| **Compete** | Every 100 steps, only the pair that explains most of the error grows, if it is clearly no accident (6 standard errors) and worth it (1% of the error) |
| **Start over** | A new input changes the errors, so the count starts from zero |
| **Stack** | Grown inputs can be combined again. Depth comes from that |
| **Guess** | Added 2026-12-30. Where no pair stands out, it grows a guess: two inputs that are on, near ones (the present) more often than far ones (the past) |

New inputs also apply to everything remembered, because the memory keeps only the given ones. With hundreds of inputs on, only the 30 with the largest weights compete.
The idea of growing where errors add up is that of [iFDD](https://dblp.org/rec/conf/icml/GeramifardDRRH11.html) (Geramifard and others, 2011).

**Three new worlds need more than two inputs together** (`--in deep`): `pick`, one bit says which of two others to believe; `pick4`, two bits point to one of four; `odd`, whether three bits are odd.

| Last quarter of 10,000 steps | Before: hand-made pairs, one horizon | Horizons, no pairs | **Horizons and growth** |
|---|---|---|---|
| 14 tiny worlds | 0.87 | 0.83 | **0.93** |
| `xgoal` | 0.68 | 0.03 | **0.88** |
| `pick` | 0.82 | 0.44 | **0.95** |
| `pick4` | 0.49 | 0.28 | **0.95** |
| `odd` | 0.02 | -0.01 | **0.56** |
| 5 small games | 0.71 | 0.76 | **0.78** |

8 new lives each, one setting for all; about 0.95 is the ceiling. It grows 40 to 85 inputs per life.

- **Where it grows matters, not how much.** Inputs grown at random leave `xgoal` at 0.01 (4 lives, one horizon).
- **Depth is used.** Limited to pairs, `pick4` falls from 0.92 to 0.75, `xgoal` from 0.91 to 0.62 and `odd` from 0.69 to 0 (4 lives).
- **`odd` was the weak spot, and guessing helps.** No two of its bits give any hint, so evidence alone finds it only by luck.

### Guessing [#guess]

Every 25 steps instead of 100, up to 1,000 grown inputs instead of 300, and a guess where there is no evidence:

| | Lives | Evidence only | **With guesses** |
|---|---|---|---|
| `parity 4`, are an odd number of four inputs on | 6 | 0.65 | **1.00** |
| `odd` | 8 | 0.39, worst 0.04 | **0.94**, worst 0.87 |
| 14 tiny worlds | 8 | 0.931 | 0.939 |
| 5 small games, 10,000 steps | 8 | 0.804 | 0.782 (± 0.024) |
| 5 small games, 4,000 steps | 16 | 0.649 | 0.664 (± 0.016) |

- **Finding the inputs is the hard part, not stacking them.** Guessing evenly among all inputs of the last six steps left `parity 4` at 0.54; preferring near ones solves it.
- **The price:** it always grows until it is full, and a puzzle takes about twice as long. On Atari growth stays off (`--grow 0`).
- Of the five settings compared with evidence only, the one that did best was chosen, on the same lives.

## Horizons [#horizons]

**One long view hides what comes at once.** Looking 50 steps ahead, a reward right now is 2% of the scale, and later luck drowns it: `pick4` got 0.33 that way and 0.88 looking 2 steps ahead.
But no one view suits all worlds: a short one fails `far`.

So the forecast is split. The first horizon says what comes at once, each further one only **what looking further adds**, each on its own scale. The move follows the sum.
The split is that of [TD(Δ)](https://arxiv.org/abs/1902.01883) (Romoff and others, 2019).

## Results [#results]

### Tiny worlds and small games [#small]

Before growth and horizons, 2026-12-28; the [newer scores](#growth) are higher.

8 new lives, 10,000 steps, last quarter; 1 is perfect, about 0.95 the ceiling with 5% random moves.

| | Mind, one setting for all | Mind, shorter foresight (`--gamma 0.9`) | [Core](/studies/agent/core) |
|---|---|---|---|
| 14 tiny worlds | 0.88 | **0.92** | 0.87 |
| `recall` | 0.88 | | 0.12 |
| `swap` | 0.89 | | 0.95 |
| 5 small games | 0.73 | **0.77** | 0.60 after 5,000 steps |

### Puzzles [#puzzles]

**The same model solves 11 of 12 small puzzles of memory and logic to at least 0.98**, 2026-12-30. An answer is a move, yes or no, +1 if right and -1 if not. It sees the puzzle's inputs, its own last answer and whether that was right, now and up to 6 steps ago. 40,000 steps, about 30 seconds; then fresh sequences, nothing learned, and it isn't told how it did. 6 lives each:

| Puzzle | Right in the test | Worst life |
|---|---|---|
| `hold`, `store`, `delay` 1, 2, 3 and 5, `change`, `xor`, `choose`, `parity 4` | 1.00 | 1.00 |
| `toggle` | 0.99 | 0.95 |
| `count 3` | 0.90 | 0.80 |
| Mean | 0.991 | |

`count 3` needs a state that its answer doesn't show: whether it has counted one or two. An earlier set of lives, with evidence only, reached 0.95 there.
Run it: `python scripts/answer.py`.

### Cells that find an answer together [#together]

**Mazes solved by cells that see only their neighbors, 2026-12-30.** Which places can be reached from the start? All cells share one mind. In every round each says yes, no or "don't know yet", from what it shows, what it said last, and how many neighbors show and said each thing. Right is +1, wrong -10, "don't know yet" 0 until the last round. 30,000 steps of a single cell, about 240 examples; 12 new lives each:

| Share right, yes and no counting the same | Without growth | With growth | [Unit](/models/unit#settings) |
|---|---|---|---|
| Mazes of 5 x 5, 8 rounds | **0.980**, 11 of 12 lives at 0.99 or more | 0.862 | 0.96 |
| The same lives in mazes of 8 x 8, 12 rounds | 0.963 | Not tested | Not tested |
| The same lives in mazes of 12 x 12, 19 rounds | **0.952** | Not tested | Not tested |
| Rule 110, a cellular automaton | 0.767 | **1.000** | 1.00 |
| Majority on a ring of 15 | 0.699 | 0.694 | 0.99 |

- **The rule carries over.** Taught on 5 x 5 only, it works in mazes almost six times as large: a small rule repeated everywhere, and an answer that no cell can see.
- **"Don't know yet" is what makes it work.** Cells that must say yes or no pass on guesses, and guesses turn into rumors: with growth, 0.66 against 0.87.
- **Random moves do harm with growth**, 0.80 against 0.87: a random answer is a lie that others pass on.
- **Growth helps rule 110 and hurts mazes,** unless it asks for strong evidence ([below](#bar)).
- **Majority fails.** Three words are too few to pass on a count. Telling how sure one is, in five words, didn't help (0.71).

#### Growing only on strong evidence [#bar]

A pair of inputs grows if its errors are clearly no accident. The mind asks for 6 standard errors, and guesses where there is no evidence. Cells that talk do better with **20 standard errors and no guesses**; that is the default of `answer_cells.py` since 2026-12-31.

| | Mazes, 5 x 5 | Rule 110 | Grown, in mazes / rule 110 |
|---|---|---|---|
| No growth | 0.98 | 0.77 | 0 |
| 6 standard errors and guesses | 0.93 | 1.00 | About 750 / 930 |
| 20 standard errors and guesses | 0.96 | 1.00 | |
| **20 standard errors, no guesses**, 32 new lives | **0.974** | **1.00** | 6 / 77 |

- Taught on 5 x 5, the same lives reach 0.918 on 8 x 8 and 0.895 on 12 x 12 (12 lives): 9 of 12 stay at 0.97 or more, three don't. Without growth 11 of 12 did.
- **Waiting doesn't help.** Growing only in the second half trades one for the other (0.967 and 0.819).
- **It isn't one setting for everything.** Without guesses `xor` and `parity 4` fall to 0.76 and 0.50, and `odd` to 0. The high bar *with* guesses does it all, but costs the tiny worlds 0.016 ± 0.008.

Run it: `python scripts/answer_cells.py --bigger 8 12`, `--in rule majority`, `--grow 0`. Records: `results/mind/cells-*.json`, `small-bar.json`.

### Atari 100k [#atari]

100,000 steps per game, then ten games with nothing learned. 3 lives per game, new seeds. 0 is random play, 1 a person.
Other scores are published ones ([SPR paper, table 4](https://arxiv.org/abs/2007.05929)).

| Games | | **Mind** | Hand-made distances | DER | SPR |
|---|---|---|---|---|---|
| All 26 | Median | **0.31** (0.23 to 0.35) | 0.25 | 0.16 | 0.42 |
| | Mean | **0.48** (0.44 to 0.52) | 0.44 | 0.29 | 0.70 |
| | Better than DER in | **17 of 26** | 16 | | |
| | Better than SPR in | **10 of 26** | 9 | | |
| 13 not tuned on before the cells | Median | **0.23** | 0.31 | 0.22 | |
| | Mean | **0.47** | 0.45 | 0.33 | |
| All but Krull | Mean | 0.42 | 0.36 | 0.25 | |

- 2026-12-29: [talking cells](#cells) with a landmark and rough distances, without growth (`--grow 0`). "Hand-made distances" is the version just before (`--cell 0`); same seeds for both.
- In brackets: 95% range from drawing the lives anew. Each of the three runs alone has a median of 0.25 to 0.33.
- **A small step, not a leap.** The two ranges overlap, and game by game the test is better in 14 and worse in 12. While learning, the reward per step is better in 15 and worse in 11 (by 0.54 standard deviations on average, with an error of 0.24).
- The 13 games were never used to choose a setting up to the cells. **The landmark and the rough distances were chosen on 12 and 14 games, five and six of them from the 13**, with other seeds.

<details>
<summary>All 26 games (* not tuned on before the cells)</summary>

| Game | Random | **Mind** | DER | SPR | Person | Mind, 0 to 1 | Hand-made distances | DER, 0 to 1 | SPR, 0 to 1 |
|---|---|---|---|---|---|---|---|---|---|
| Krull | 1,598 | **3,899** | 2,852 | 3,689 | 2,666 | 2.16 | 2.35 | 1.17 | 1.96 |
| RoadRunner * | 11.5 | **15,067** | 9,600 | 14,220 | 7,845 | 1.92 | 2.07 | 1.22 | 1.81 |
| Freeway | 0.0 | **29.6** | 27.9 | 24.4 | 29.6 | 1.00 | 0.95 | 0.94 | 0.82 |
| Boxing | 0.1 | **10.9** | 0.2 | 35.8 | 12.1 | 0.90 | 0.45 | 0.01 | 2.97 |
| CrazyClimber * | 10,780 | **32,689** | 16,185 | 42,924 | 35,829 | 0.87 | 0.55 | 0.22 | 1.28 |
| Gopher * | 258 | **1,928** | 350 | 715 | 2,412 | 0.78 | 0.68 | 0.04 | 0.21 |
| Pong | -20.7 | **-0.1** | -19.3 | -5.9 | 14.6 | 0.58 | 0.58 | 0.04 | 0.42 |
| Kangaroo * | 52.0 | **1,787** | 779 | 3,276 | 3,035 | 0.58 | 0.49 | 0.24 | 1.08 |
| KungFuMaster * | 258 | **13,164** | 14,346 | 13,193 | 22,736 | 0.57 | 0.52 | 0.63 | 0.58 |
| Breakout | 1.7 | **17.9** | 1.9 | 17.1 | 30.5 | 0.56 | 0.24 | 0.01 | 0.53 |
| UpNDown | 533 | **6,261** | 2,877 | 28,138 | 11,693 | 0.51 | 0.23 | 0.21 | 2.47 |
| BankHeist | 14.2 | **316** | 51.0 | 381 | 753 | 0.41 | 0.41 | 0.05 | 0.50 |
| Assault * | 222 | **426** | 431 | 571 | 742 | 0.39 | 0.31 | 0.40 | 0.67 |
| MsPacman * | 307 | **1,853** | 1,204 | 1,313 | 6,952 | 0.23 | 0.34 | 0.13 | 0.15 |
| Jamesbond * | 29.0 | **85.0** | 302 | 365 | 303 | 0.20 | 0.26 | 1.00 | 1.23 |
| BattleZone * | 2,360 | **7,675** | 10,125 | 16,651 | 37,188 | 0.15 | 0.22 | 0.22 | 0.41 |
| Qbert * | 164 | **1,858** | 1,153 | 669 | 13,455 | 0.13 | 0.12 | 0.07 | 0.04 |
| ChopperCommand * | 811 | **1,520** | 862 | 975 | 7,388 | 0.11 | 0.18 | 0.01 | 0.02 |
| Alien * | 228 | **960** | 740 | 802 | 7,128 | 0.11 | 0.11 | 0.07 | 0.08 |
| DemonAttack | 152 | **326** | 508 | 545 | 1,971 | 0.10 | 0.02 | 0.20 | 0.22 |
| Asterix | 210 | **848** | 471 | 978 | 8,503 | 0.08 | 0.08 | 0.03 | 0.09 |
| Hero | 1,027 | **3,145** | 6,857 | 7,019 | 30,826 | 0.07 | 0.11 | 0.20 | 0.20 |
| Amidar | 5.8 | **101** | 189 | 176 | 1,720 | 0.06 | 0.09 | 0.11 | 0.10 |
| Frostbite | 65.2 | **239** | 867 | 1,822 | 4,335 | 0.04 | 0.05 | 0.19 | 0.41 |
| Seaquest | 68.4 | **364** | 354 | 583 | 42,055 | 0.01 | 0.00 | 0.01 | 0.01 |
| PrivateEye * | 24.9 | **23.8** | 97.8 | 124 | 69,571 | 0.00 | 0.00 | 0.00 | 0.00 |

</details>

### Growth and horizons on Atari [#atari-growth]

**No gain so far.** Ten tuning games, 3 lives each, same seeds; differences this small are noise.

| | Mean | Median | Time |
|---|---|---|---|
| Before (the version of the 26 games, commit `faf6a5a`) | 0.25 | 0.17 | |
| Horizons 0, 0.8, 0.98 | 0.28 | 0.14 | |
| **Today's setting:** horizons 0, 0.8, 0.95 and growth | 0.20 | 0.15 | About 17 min |
| The same without growth | 0.24 | 0.16 | About 7 min |
| Actions share parts (direction, fire), horizons to 0.98 | 0.26 | 0.16 | Dropped |

**Why growth doesn't help here:** the adapter already offers the useful combinations. Readers fitted to five recorded lives forecast the coming reward as well with one layer as with a hidden one:

| Correlation with the reward of the next 10 steps or so | Pong | DemonAttack | Seaquest | Breakout | Hero |
|---|---|---|---|---|---|
| One layer | 0.87 | 0.38 | 0.47 | 0.90 | 0.99 |
| With a hidden layer | 0.88 | 0.38 | 0.48 | 0.91 | 1.00 |

Another step rule doesn't help either: of 14 tried on the recordings, today's is among the best. So what limits the weak games is neither depth nor the step rule. Open: what the inputs leave out, and exploring.

### Simpler inputs on Atari [#atari-inputs]

Can growth replace the hand-made distances? **No, not as it works today.** Ten tuning games, 3 lives each, all with exploring:

| Inputs | Mean | Median | Time |
|---|---|---|---|
| **Places and all distances** (kept) | 0.29 | 0.23 | 1 |
| Places only | 0.21 | 0.08 | About half |
| Places only, and growth from pairs | 0.21 | 0.07 | |
| Places, and kinds of distances ("red relative to blue") woken where errors persist | 0.30 | 0.22 | About 1 |

- **A grown pair is tied to one spot.** "Ball just left of the paddle" has to be learned anew at every place. That needs a [rule shared by all places](/vision#today).
- Freeway, Boxing and Pong need the distances most; BankHeist does as well without.
- Waking kinds of distances looked clearly better on three lives, and worse on three new ones. It gains nothing, so it was dropped.

### What limits the weak games [#limits]

Six games far behind SPR, 3 lives each, talking cells without the landmark:

| | 100,000 steps | Practice three times as much | **Three times the experience** | SPR, 100,000 steps |
|---|---|---|---|---|
| CrazyClimber | 0.76 | 0.82 | **2.06** | 1.28 |
| Boxing | 0.56 | 0.44 | **1.82** | 2.97 |
| Kangaroo | 0.50 | 0.51 | 0.49 | 1.08 |
| UpNDown | 0.34 | 0.31 | 0.45 | 2.47 |
| Jamesbond | 0.07 | 0.13 | **0.28** | 1.23 |
| Frostbite | 0.05 | 0.05 | 0.22, one life of three | 0.41 |

**It learns too little from each experience.** Going over the same memories more often doesn't make up for it, and looking further ahead (to 0.98) doesn't help either. In UpNDown and Kangaroo more experience hardly helps: something else is missing.

### A second layer that learns what comes next [#second]

**Five versions tested, none kept.** Every input learned what tends to be on later, reward or not. A layer on top read those expectations and helped to choose the move, with no error sent back. 14 games, 50,000 steps, 3 lives; gain in reward while learning, in standard deviations:

| Against the model without it, 9 lives | Gain, with its error |
|---|---|
| 64 units | -0.37 ± 0.18 |
| 512 units that compete, 16 speak at a time | -0.88 ± 0.18 |
| The same with a smaller share of the learning | -0.26 ± 0.18 |

Two more versions, without rough distances, were also worse than the model of that time.

- **It predicted well and played worse.** In three games it explained about 80% of what came later, measured on memories it had practiced on.
- **Why is open.** The guess that shared units overwrite each other's lessons didn't hold: competing units, which share less, did worse.
- A sixth version, without looking ahead, was stopped before it finished.

### Moves made of parts, and lost lives [#parts]

**No clear gain, not kept.** 14 games, 50,000 steps, reward while learning against 15 lives of today's model:

| | Lives | Gain, with its error |
|---|---|---|
| A move also shares what its direction and its fire button learned | 9 | 0.14 ± 0.11 |
| A move is only its direction and its fire button | 3 | 0.15 ± 0.17 |
| As the first, plus one part common to all moves | 3 | 0.28 ± 0.17 |
| The same again, new lives | 6 | 0.05 ± 0.13 |
| A lost life counts as an end | 3 | -0.26 ± 0.17 |

**How to compare from now on:** with 3 lives per game a difference below 0.4 can be luck. Three lives of the model itself came out 0.48 ± 0.19 better than six others of the same model.

### A deep network on the same inputs [#network]

**Is adding up votes too simple a learner?** Not compared with the network tested here. A standard deep Q-network got the same inputs, steps and 14 games; gain in reward while learning, in standard deviations against 9 lives of today's model:

| Network, 3 lives per game | Reward while learning | Test at the end | Better in |
|---|---|---|---|
| One update per step, looking about 33 steps ahead | -1.18 ± 0.18 | -0.63 ± 0.18 | 3 of 14 |
| Two updates per step, about 100 steps ahead | -1.99 ± 0.18 | -1.07 ± 0.18 | 2 of 14 |

- **Only these two settings were tried**, and the cells have had far more tuning. So this doesn't show that no network could do better, only that a hidden layer isn't an easy gain.
- It did better while learning in Jamesbond, Hero and, with one update, Frostbite. With 3 lives, that may be luck.
- The network: 64 numbers per input, added up; one hidden layer of 256; dueling, double, 10-step returns; 32 memories per update.

### Several learners in one life [#crowd]

**None helps, none kept.** 14 games, 50,000 steps, 6 lives per game, in standard deviations against 15 lives of today's model:

| | Reward while learning | Test at the end |
|---|---|---|
| Three learners share the memory, each practices stretches of its own choice; they vote on every move | -0.08 ± 0.13 | -0.16 ± 0.13 |
| The same three take turns: one leads for 1 to 1,000 steps | -0.25 ± 0.13 | -0.04 ± 0.13 |
| One learner that acts on an average of its recent weights | -0.70 ± 0.13 | -0.22 ± 0.13 |

- **Noise from the choice of memories isn't the limit:** voting should even it out, and gains nothing for twice the time.
- **Acting on late lessons costs a lot.** The averaged weights lag a few hundred steps behind, and 12 of 14 games got worse while learning.

### Learning sooner, and more curiosity [#sooner]

**None helps, none kept.** 14 games, 50,000 steps, 6 lives per game, against the same 15 lives of today's model:

| | Reward while learning | Test at the end |
|---|---|---|
| Of three memories, practice the one it was most wrong about | 0.10 ± 0.13 | 0.01 ± 0.13 |
| Every 5 steps, also practice the 20 steps that just happened | -0.13 ± 0.13 | -0.18 ± 0.13 |
| Learning steps twice as big | -0.22 ± 0.13 | -0.14 ± 0.13 |
| The newest input counts in full, not the average over all | -0.26 ± 0.13 | -0.14 ± 0.13 |
| The same, three times as strong | -1.07 ± 0.13 | -0.50 ± 0.13 |
| About a third of today's newness | -0.22 ± 0.13 | -0.14 ± 0.13 |
| 2% random moves instead of 5% | -0.01 ± 0.13 | -0.08 ± 0.13 |

- **Today's amount of exploring is about right:** more newness and less newness both came out lower.
- **More curiosity costs more.** At three times the strength all 14 games got worse while learning, Kangaroo among them, which it was meant to help.
- **Alien shows about 217 things per frame, and the cells take 100.** Room for 300 gains nothing clear (0.088 ± 0.015 against 0.081 ± 0.011 in the test, 6 lives each) and takes 60% more time, so the limit stays.

### Which thing am I? [#me]

**A cell can find out that it is the one the moves steer, but listening to it more made play worse.** Each thing collects evidence: how much better the move just made explains where it went than no move does. It takes the evidence along as it moves. While moving at random, it had an answer in at least 80% of the steps in 9 of 15 games, and hardly ever in UpNDown.

14 games, 50,000 steps, 6 lives per game, against 15 lives of today's model:

| | Reward while learning | Test at the end |
|---|---|---|
| "Me" is one more kind of thing, which all others hear of | -0.36 ± 0.13 | -0.29 ± 0.13 |
| Only "me" tells about distances, in half the time | -0.97 ± 0.13 | -0.70 ± 0.13 |

- **What the other things hear matters too.** Without their distances, 12 of 14 games got worse.
- Not kept as an input. Using it to [imagine other moves](#imagined) didn't help either.

### Imagined practice [#imagined]

**What if I had made another move? Imagining it didn't help, not kept.** From a remembered step, everything else stays as it really happened, but ["me"](#me) goes where another move took it at some other time. The mind then learns what that move would have been worth. Steps with a reward or a lost life are skipped. Five imagined steps per real one, 14 games, 50,000 steps, 6 lives per game, against 15 lives of today's model:

| | Reward while learning | Test at the end |
|---|---|---|
| Imagined steps count as much as real ones | -0.80 ± 0.13 | -0.46 ± 0.13 |
| They count a third | -0.13 ± 0.13 | -0.14 ± 0.13 |
| A third, with a better forecast of where "me" goes | -0.46 ± 0.13 | -0.11 ± 0.13 |

- **Better forecasts didn't rescue it.** Counting in how "me" was just moving puts it exactly right in 57% of cases in Pong (43% before) and 70% in Breakout (49%), and play got no better.
- **Why it hurts is open.** Not tested: whether imagining misses what a move changes besides the place of "me", or whether values learned from values, without a real outcome, drift.

### Dreaming from memory [#dreams]

**Memories as the world model: realistic, but no gain, not kept.** Here nothing is made up. A practiced stretch of 20 steps goes on with what really followed a similar situation at another time. Similar means sharing many of the inputs that are rarely on.

**Memory foretells reward about as well as the mind does.** One life per game, 15,000 steps; correlation with the reward of the next 60 steps, nearer ones counting more:

| | Pong | Breakout | MsPacman | Krull | RoadRunner | Boxing |
|---|---|---|---|---|---|---|
| The mind's forecast | 0.68 | 0.90 | 0.87 | 0.84 | 0.17 | -0.05 |
| The ten most similar memories | 0.74 | 0.89 | 0.85 | 0.71 | 0.20 | 0.04 |

Dreaming didn't make it play better. 14 games, 50,000 steps, against 15 lives of today's model:

| | Lives | Reward while learning | Test at the end |
|---|---|---|---|
| Go on from the most similar memory | 12 | 0.02 ± 0.10 | 0.03 ± 0.10 |
| Of a few similar ones, from the one that went best | 6 | -0.03 ± 0.13 | -0.08 ± 0.13 |
| All practice may dream, looser matches | 6 | -0.34 ± 0.13 | -0.17 ± 0.13 |
| Unfamiliar situations count as news | 6 | -0.26 ± 0.13 | -0.15 ± 0.13 |

- The first six lives of the first row looked promising (0.17), the next six didn't (-0.12).
- **A likely reason:** what similar memories know, the mind has mostly learned already. Both together foretell hardly better than the mind alone, except in Pong.
- With a stricter bar for "similar", dreams were rare (0.1 to 11% of practice) and changed nothing.
- **Unfamiliar situations are where forecasts tend to be wrong** (correlation up to 0.54, in MsPacman). That may still be of use for how far to trust a forecast.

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
| Games that hardly start | DemonAttack 0.10, Seaquest 0.01, PrivateEye 0.00, Frostbite 0.04 |
| Lives differ a lot | Pong: -5.5, 17.0, -11.8 points |
| Growth needs a hint | Three inputs of which no two say anything are found only by luck (`odd`) |
| Memory grows | It keeps every step |

Run it: `python scripts/live.py` (tiny worlds and games, about a minute), `--in deep`, `--in Pong Boxing --steps 99400`, `--in atari --steps 99400`. On Atari, `--grow 0` takes less than half the time; `--place 0` and `--rough 0` take the landmark and the rough distances away, `--cell 0` brings back hand-made distances.
Records: `results/mind/`.

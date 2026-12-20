---
title: Grid Log
description: "Every run of the grid study, 2026-12-16 to 12-19: sign cells, local fields, pushers, shared memory, the adaptive medium, control signals and the paddle. Distilled in the grid study."
date: 2026-12-16
model: medium
tags: [ball, medium, log]
---

# Grid study: full log

> **Archived** 2026-12-20: every run of the grid study, as recorded. The distilled study is
> [Grid study](/studies/cell/grid).

A new direction, and a fresh start. A grid of simple cells watches a ball cross a square world. Each cell learns to
anticipate when the ball is about to enter its own pixel. It also signals when the input looks unfamiliar.

![A ball crosses the grid; target cells lie ahead of it; each cell sums the frames into a drive and outputs a graded estimate and a surprise](/_assets/diagrams/ball-cell.svg "inline")

## Summary [#summary]

| Item | State |
|---|---|
| Status | Stage 1 screened (4 seeds); background 0 and balanced errors adopted |
| Code | `arlu/balls.py` (worlds), `arlu/field.py` (cells, torch), `scripts/grid.py` (study) |
| First question | Can one sign cell per pixel and horizon anticipate a straight ball, and does its surprise mark unseen inputs? |
| First answer | Cells rank well (shared map: AUC 0.99 at h1, 0.86 at h8), but signs flip only at short horizons, and surprise misses unseen speeds |

## Working assumptions [#assumptions]

| Assumption | Detail |
|---|---|
| Input | Background 0, ball +1 |
| Noise | Gaussian input noise in training only; fresh every step and pixel; σ drawn per episode |
| Targets | Fixed signs: T = +1 if the ball enters the cell's pixel within h steps, else −1 |
| Learning | Error on the drive, before the tanh: e = T − d. It pulls the drive back on overshoot, so seen inputs settle at \|d\| ≈ 1. Errors are weighted by each sign's rarity (running, per cell) |
| Estimate | Graded output y = tanh(d) |
| Surprise | s = max(0, \|d\| − 1): how far the drive overshoots what the cell learned. No extra learning; an output for downstream use, it does not gate learning |
| Confidence | \|d\| below 1 means unsure, and shows in the estimate itself |
| Weights | Own weights per cell; shared (translation) weights as the control |
| Hardware | Tensors shaped (batch, channel, *space), so grids extend to volumes; GPU first |

Known limits: an unseen input that falls *short* of \|d\| = 1 reads as unsure, not surprising. And the drive is one
projection of the input: a cell sees novelty only along the directions its weights read. Stacks of cells per input (later) give more projections.

## The cell [#cell]

| Step | Rule |
|---|---|
| Read | x = frame t (one-frame) or frames t and t−1 (two-frame), all pixels, plus noise while training |
| Drive | d = w · x + b |
| Outputs | Estimate y = tanh(d); surprise s = max(0, \|d\| − 1) |
| Long-term learning | w ← w + η (T − d) x, once the target is known (h steps later) |

One cell per pixel and horizon: horizons h ∈ {1, 2, 4, 8} are channels.

## Worlds [#worlds]

Each episode draws its entry point, direction and speed; the path is then fixed. Noise is the only randomness the
cells face within an episode. All worlds share one interface: reset an episode, step a frame.

| World | Motion | Tests | Stage |
|---|---|---|---|
| straight | Enters one side, crosses in a line, exits the far side | Input → sign mapping; noise robustness | 1 |
| bounce | Reflects off the walls (angle in = angle out) | Longer horizons; direction changes | 2 |
| wave | Oscillating path | Memory and timing | 2 |
| reversal | Direction reverses during the episode | Surprise, then relearning: short- vs long-term | 2 |
| 3D trajectory | Depth shown as size or brightness | Hidden state; volumes | 3 |
| paddle | The cells act on a paddle | Acting; drive and value | 3 |

## Stage 1 tests [#tests]

Straight world, 16 × 16 pixels, horizons 1, 2, 4 and 8.

| Test | Principle | If yes | If no |
|---|---|---|---|
| One vs two frames | Direction needs two frames | Two frames win at every horizon; keep them | One frame suffices: speed and direction are guessable from position |
| Own vs shared weights | Own weights learn as well as a shared map | Keep own weights (true cells) | Shared weights or more data per cell needed |
| Horizons | Linear cells reach far ahead on a straight path | Scores stay high up to h = 8 | Find where they fall, and why |
| Surprise | Overshoot marks unseen inputs | Surprise higher on unseen speeds and on two balls than on seen episodes | Familiarity needs more than one projection |
| Rare targets | The delta rule copes with rare +1 targets | Positives are caught (balanced accuracy well above 0.5) | Weight the rare sign, or change the error |

## Scoring [#scoring]

| Item | Detail |
|---|---|
| Test | Fresh episodes, free-running: no noise, no learning, no truth |
| Estimate | Balanced accuracy of sign(y) against T, and AUC of y, per horizon |
| Surprise | Mean surprise on unseen episodes (unseen speed, second ball) over seen ones |
| Yardsticks | Always −1 (balanced accuracy 0.5); best linear fit on the same inputs, offline |
| Seeds | Screen on a few, confirm on new seeds |

## Possible extensions [#extensions]

Kept out for now, to keep the cell as simple as possible.

| Extension | Idea | Dropped from stage 1 because |
|---|---|---|
| Short-term learning | A fast, per-cell bound on how far \|d\| usually strays from 1 (β ← running mean of \| \|d\| − 1 \|); surprise = deviation / β. Two time scales: bounds adapt fast, weights slow | The plain overshoot rule needs no learning. Same seeds: as good with own weights (two balls 1.00 both), worse with shared (0.85 → 0.52), whose drives stay below 1 |
| Competing time targets | The input seeds a hidden world state; population A pushes it toward the next frame, population B toward a later step, and so on. Each cell's target becomes how far the hidden state must be pushed to reach its own time-shifted target, a competitive dynamic | Proposed 2026-12-17; after the A + B test |

## Plan [#plan]

| Step | Delivers |
|---|---|
| 1 | Straight world and the cell field on the GPU; the stage 1 tests |
| 2 | Live page: ball, target, estimate and surprise per horizon, with scores; replays recorded runs |
| 3 | Bounce, wave and reversal worlds |
| 4 | Stacks of cells per input with wave-like selection, layers, pooling into larger cells, control-signal bias (to be specified) |
| 5 | 3D trajectory (volumes) and paddle |

## Results [#results]

Stage 1 screen: straight world, 16 × 16, 20 000 training steps, 1 000 test steps, 4 seeds
(`results/grid/stage1.json`). It needed two changes to the agreed cell, both adopted:

| Change | Why | Effect (2 frames, own, h1) |
|---|---|---|
| Background 0 instead of −1 | A −1 background makes the input norm about 512, so each normalized step is tiny | AUC 0.66 → 0.94 |
| Errors weighted by sign rarity (per cell, running) | +1 targets are rare; plain errors keep the drive below 0 everywhere | balanced accuracy 0.50 → 0.74 |

Balanced accuracy / AUC of the estimate per horizon (chance 0.50 / 0.50):

| Frames | Weights | h1 | h2 | h4 | h8 |
|---|---|---|---|---|---|
| 1 | own | 0.65 / 0.89 | 0.58 / 0.79 | 0.53 / 0.64 | 0.51 / 0.56 |
| 1 | shared | 0.63 / 0.99 | 0.52 / 0.98 | 0.50 / 0.95 | 0.50 / 0.87 |
| 2 | own | 0.71 / 0.94 | 0.62 / 0.86 | 0.55 / 0.71 | 0.52 / 0.59 |
| 2 | shared | **0.81 / 0.99** | 0.67 / 0.98 | 0.50 / 0.95 | 0.50 / 0.86 |
| 2 | best linear fit (unbalanced) | 0.50 / 0.96 | 0.50 / 0.91 | 0.50 / 0.81 | 0.50 / 0.70 |

Surprise, s = max(0, \|d\| − 1): AUC of a frame's mean surprise, unseen episodes against seen ones (ties count
half). The removed bound rule on the same seeds (2 frames) for comparison:

| Frames | Weights | Fast balls | Two balls | Bound rule: fast / two |
|---|---|---|---|---|
| 1 | own | 0.49 | 1.00 | |
| 1 | shared | 0.50 | 0.50 | |
| 2 | own | 0.42 | 1.00 | 0.50 / 1.00 |
| 2 | shared | 0.50 | 0.51 | 0.49 / 0.85 |

| Finding | Reading |
|---|---|
| Shared weights rank far better at every horizon | One map gets 256× the data; own cells see the ball pass only a few dozen times |
| Own cells near the best fit at h1, behind it at h8 | Online learning is short of data, not of capacity, at short horizons |
| Two frames help less than expected | A linear cell can only *add* the two frames; direction is an AND (there, then here) |
| Good ranking, but no +1 answers at h4 and h8 | The threshold at 0 is off; open: calibration or slow bias learning |
| Surprise catches two balls, not fast balls | Two balls double the input; a faster ball looks like a slow one to a linear projection |
| Shared cells never overshoot | Their drives stay below 1 on every test, so overshoot surprise is silent there |

### Random hidden cells [#hidden]

Can a nonlinear layer separate the drives? 16 fixed random hidden cells per pixel, each tanh(w · patch) over a
3 × 3 patch of both frames, no bias; output cells unchanged (`results/grid/hidden.json`, same 4 seeds).

| Weights | Hidden | h1 | h2 | h4 | h8 | Surprise: fast / two |
|---|---|---|---|---|---|---|
| own | none | 0.71 / 0.94 | 0.62 / 0.86 | 0.55 / 0.71 | 0.52 / 0.59 | 0.42 / 1.00 |
| own | 16 random | 0.72 / 0.93 | 0.66 / 0.87 | 0.57 / 0.75 | 0.52 / 0.63 | 0.55 / 0.90 |
| shared | none | 0.81 / 0.99 | 0.67 / 0.98 | 0.50 / 0.95 | 0.50 / 0.86 | 0.50 / 0.51 |
| shared | 16 random | 0.76 / 0.99 | 0.63 / 0.97 | 0.50 / 0.90 | 0.50 / 0.71 | 0.50 / 0.50 |

Random hidden cells barely help own cells and hurt shared ones; drives still don't reach +1 far ahead, and shared
surprise stays silent. Random features are not selective enough for "there, then here".

### Local fields [#local]

Surprise set aside. Each cell reads a 3 × 3 patch of the frames and the same patch of its neighbors' last
estimates (itself included); drive d = w_in · world + w_nb · state + b; both weight sets learn toward T; the state
(tanh of the drive) persists across world steps; one pass per step; one field per horizon. Code: `arlu/local.py`,
`scripts/local.py` (`results/grid/local.json`, 4 seeds). Balanced accuracy / AUC:

| Frames | Weights | Neighbors | h1 | h2 | h4 | h8 |
|---|---|---|---|---|---|---|
| 1 | own | on | 0.62 / 0.72 | 0.55 / 0.62 | 0.52 / 0.59 | 0.51 / 0.56 |
| 1 | own | off | 0.65 / 0.75 | 0.55 / 0.59 | 0.51 / 0.58 | 0.51 / 0.55 |
| 1 | conv | on | 0.63 / 0.86 | 0.52 / 0.83 | 0.50 / 0.70 | 0.50 / 0.62 |
| 1 | conv | off | 0.55 / 0.85 | 0.52 / 0.80 | 0.50 / 0.60 | 0.50 / 0.57 |
| 2 | own | on | 0.62 / 0.70 | 0.55 / 0.62 | 0.52 / 0.60 | 0.51 / 0.57 |
| 2 | own | off | 0.63 / 0.74 | 0.54 / 0.59 | 0.51 / 0.60 | 0.51 / 0.55 |
| 2 | conv | on | 0.60 / 0.85 | 0.52 / 0.86 | 0.50 / 0.69 | 0.50 / 0.61 |
| 2 | conv | off | 0.58 / 0.85 | 0.52 / 0.86 | 0.50 / 0.69 | 0.50 / 0.61 |

The h8 field along the ball's line (conv, 2 frames, neighbors on): −0.44, −0.22, −0.43 at 1 px behind, at, and
1 px ahead of the ball; −0.53 everywhere else.

| Finding | Reading |
|---|---|
| The field lights up only around the ball, symmetric front and back | No cell knows the direction, so nothing can travel ahead |
| Two frames add nothing, even at h1 | Direction is still an AND inside the patch, and a weighted sum can't form it |
| Neighbors help conv a little (h4 AUC 0.60 → 0.70 with 1 frame), own cells not at all | The state holds where the ball was, but "was there, is here" is the same AND |
| Own weights fall far behind conv | A cell with 27 weights of its own sees the ball pass too rarely to learn them |
| The state sits near −0.54 everywhere | A dense input again: it swamps each normalized step, as the −1 background did |

### Sparse state and products [#products]

Two changes to the local cell: the state is (y + 1) / 2, so cells answering −1 share about 0; and a third weight
set on the products of world patch × state patch (pᵀ V s), so a cell's response to its neighbors depends on its
own input. All 12 variants and 4 seeds run in one batch on the same episodes (`results/grid/local2.json`, 2 min).

| Frames | Weights | Terms | h1 | h2 | h4 | h8 |
|---|---|---|---|---|---|---|
| 1 | conv | world | 0.55 / 0.85 | 0.52 / 0.80 | 0.50 / 0.60 | 0.50 / 0.57 |
| 1 | conv | + neighbors | 0.62 / 0.92 | 0.53 / 0.84 | 0.53 / 0.75 | 0.50 / 0.63 |
| 1 | conv | + products | **0.77 / 0.98** | **0.64 / 0.89** | 0.51 / 0.75 | 0.50 / 0.70 |
| 2 | conv | world | 0.58 / 0.85 | 0.52 / 0.86 | 0.50 / 0.69 | 0.50 / 0.61 |
| 2 | conv | + neighbors | 0.62 / 0.93 | 0.52 / 0.88 | 0.52 / 0.78 | 0.50 / 0.67 |
| 2 | conv | + products | 0.73 / 0.93 | 0.58 / 0.87 | 0.51 / 0.75 | 0.50 / 0.71 |
| 1–2 | own | any | 0.62–0.65 / 0.69–0.79 | ≤ 0.55 / 0.59 | ≤ 0.52 / 0.60 | 0.51 / ≤ 0.55 |

The h8 field along the ball's line (conv, 1 frame, products): −0.44, −0.29, −0.39 at 1 px behind, at, and 1 px
ahead of the ball; −0.53 elsewhere.

| Finding | Reading |
|---|---|
| Products give conv h1 AUC 0.98 from one frame | Local cells with a state match the all-pixel shared cells (0.99 with two frames): the state replaces the second frame |
| The bump now tilts forward | Direction starts to form, but only 1 px around the ball |
| Far horizons still near chance on balanced accuracy | Nothing travels ahead of the ball: one pass per step moves news 1 px, barely faster than the ball |
| Own weights stay noise | Too few passes of the ball per cell for 27–189 weights |

### Passes per step [#passes]

The same cells (conv, 1 frame, products) with more passes per world step; each pass also learns
(`results/grid/local-passes{2,4,8}.json`).

| Passes | h1 | h2 | h4 | h8 | Field away from the ball |
|---|---|---|---|---|---|
| 1 | 0.77 / 0.98 | 0.64 / 0.89 | 0.51 / 0.75 | 0.50 / 0.70 | −0.55 |
| 2 | 0.75 / 0.99 | 0.57 / 0.92 | 0.50 / 0.82 | 0.50 / 0.70 | −0.61 |
| 4 | 0.70 / 0.99 | 0.50 / 0.97 | 0.50 / 0.89 | 0.50 / 0.71 | −0.67 |
| 8 | 0.62 / 0.99 | 0.50 / 0.97 | 0.50 / 0.88 | 0.50 / 0.69 | −0.71 |

| Finding | Reading |
|---|---|
| Ranking improves at h2 and h4 (AUC 0.89 → 0.97, 0.75 → 0.89) | Extra passes let neighbors' answers refine each cell's |
| Sign answers get worse, even at h1 | Every drive sinks toward −1; positives stay below 0 |
| h8 unchanged; the field still lights only 1 px around the ball | Passes settle into a still bump each frame, not a wave running ahead |

### Many worlds per step, learning rules [#rules]

Each seed's weights now learn from 32 worlds at once (mean of their updates; each world keeps its own state).
Conv, 1 frame, products; `results/grid/rules-*.json`. Rules: **rarity** (errors weighted by sign rarity), **plain**,
**unit** (targets in {0, 1}, cut at 0.5), **floor** (plain errors; a per-cell floor added to the answer rises while
the cell answers +1 less often than its targets are +1).

| Steps (time) | Rarity | Plain | Unit | Floor |
|---|---|---|---|---|
| 500 (18 s for all 4) | 0.77 / 0.83, h8 0.56 / 0.60 | 0.50 / 0.93, h8 0.50 / 0.59 | 0.65 / 0.73, h8 0.44 / 0.48 | 0.50 / 0.94, h8 0.50 / 0.60 |
| 1 000 (28 s) | 0.87 / 0.92, h8 0.58 / 0.62 | 0.50 / 0.95, h8 0.50 / 0.59 | 0.85 / 0.83, h8 0.50 / 0.46 | 0.50 / 0.95, h8 0.50 / 0.63 |
| 4 000 (92 s) | **0.94 / 0.98**, h8 **0.63 / 0.69** | 0.50 / 0.98, h8 0.50 / 0.59 | 0.92 / 0.98, h8 0.59 / 0.61 | 0.50 / 0.98, h8 0.51 / 0.63 |

Rarity at 4 000 steps, all horizons: 0.94 / 0.98, 0.85 / 0.91, 0.71 / 0.76, 0.63 / 0.69. With 4 passes per step (2 000 steps)
(learning on every pass): **0.99 / 0.99, 0.91 / 0.98, 0.74 / 0.91, 0.67 / 0.79**; learning on the last pass only:
0.93 / 0.99, 0.85 / 0.97, 0.64 / 0.79, 0.59 / 0.75. The h8 field with 4 passes: +0.11, +0.35, +0.46, +0.34, +0.09 from
2 px behind to 2 px ahead of the ball; −0.11 elsewhere.

| Finding | Reading |
|---|---|
| 32 worlds per step: better in 4 000 steps than 20 000 single-world steps | Averaged updates are steadier; sign answers now pass 0.5 at every horizon |
| Plain errors never answer +1 | Rare positives are averaged away |
| Targets in {0, 1} match rarity, no better | The same problem rescaled |
| The floor lifts every drive alike and has not caught up by 4 000 steps | It moves the cut, slowly, but doesn't separate +1 from −1 cells |
| 4 passes, learning on every pass, is best | The lit region widens to ±2 px, still symmetric: no wave ahead yet |

### Sweeps and 5 × 5 patches [#sweeps]

Conv, 1 frame, products, rarity, 2 000 steps (`results/grid/{patch5,sweep3,sweep5}.json`). A sweep updates one line
of cells at a time across the field (one direction per world step, four in turn); only the active line learns
and writes its state, and the next line reads it.

| Setup | h1 | h2 | h4 | h8 | h8 field at 2 px behind / at / 2 px ahead |
|---|---|---|---|---|---|
| 3 × 3, 4 passes | **0.99 / 0.99** | **0.91 / 0.98** | **0.74 / 0.91** | **0.67 / 0.79** | +0.11 / +0.46 / +0.09 |
| 5 × 5, 4 passes | 0.97 / 0.99 | 0.89 / 0.97 | 0.60 / 0.83 | 0.63 / 0.69 | −0.04 / +0.40 / −0.04 |
| 3 × 3, sweep | 0.91 / 0.99 | 0.78 / 0.96 | 0.63 / 0.89 | 0.58 / 0.73 | −0.13 / +0.27 / −0.13 |
| 5 × 5, sweep | 0.90 / 0.99 | 0.77 / 0.90 | 0.55 / 0.70 | 0.56 / 0.60 | −0.15 / +0.23 / −0.15 |

| Finding | Reading |
|---|---|
| Neither helps; both narrow the lit region | More reach per pass doesn't make cells relay |
| The far fields stay symmetric 2 px and more from the ball | A cell beside a lit neighbor can't tell whether the ball heads its way: each cell shares one number, its own estimate for its own horizon |
| The profile's ±1 px bins mix in the ball's own pixel | Read asymmetry at 2 px and beyond |

### Reading every horizon's state [#cross]

Each cell's neighbor and product terms read the state of all four horizons' fields in its patch (36 values
instead of 9). Conv, 1 frame, products, 4 passes, 2 000 steps (`results/grid/cross.json`). The profile now
measures from the center of the ball's pixel.

| State read | h1 | h2 | h4 | h8 |
|---|---|---|---|---|
| Own horizon | 0.99 / 0.99 | 0.91 / 0.98 | 0.74 / 0.91 | 0.67 / 0.79 |
| All horizons | 0.99 / 0.99 | **0.93 / 0.98** | **0.83 / 0.94** | **0.70 / 0.81** |

Fields along the ball's line, from 3 px behind to 3 px ahead of the ball's pixel (all horizons read):

| Field | −3 | −2 | −1 | 0 | +1 | +2 | +3 |
|---|---|---|---|---|---|---|---|
| h1 | −0.66 | −0.40 | +0.60 | +0.70 | +0.54 | −0.52 | −0.72 |
| h4 | +0.13 | +0.44 | +0.54 | +0.63 | +0.38 | +0.20 | −0.19 |
| h8 | +0.13 | +0.30 | +0.43 | +0.59 | +0.34 | +0.16 | −0.02 |

| Finding | Reading |
|---|---|
| Scores rise at h2–h8 | The far fields light a wider region |
| Every field lights the pixel behind as much as the one ahead; far fields light more behind | The fields mark where the ball is and was (a trail), not where it goes |
| Yet h1 scores 0.99 | One wrong pixel behind costs about 0.4% of the −1 cells: balanced accuracy and AUC barely see direction |

### Near score [#near]

All-cell scores barely see direction, so two measures were added: the **near score** (balanced accuracy / AUC
over cells within 3 px of the ball's pixel only, where ahead vs behind decides), and the **contrast** (mean
estimate 2–3 px ahead minus 2–3 px behind; positive = the field leans the way the ball goes). Conv, 4 passes,
2 000 steps (`results/grid/rescore.json`, `rescorecross.json`). h1 and h8:

| Frames | Terms | State read | h1 all | h1 near | h8 all | h8 near | h8 contrast |
|---|---|---|---|---|---|---|---|
| 1 | world | — | 0.90 / 0.85 | 0.83 / 0.80 | 0.55 / 0.52 | 0.58 / 0.57 | 0.00 |
| 1 | products | own | 0.99 / 0.99 | 0.85 / 0.88 | 0.67 / 0.79 | 0.55 / 0.62 | −0.03 |
| 1 | products | all | 0.99 / 0.99 | 0.85 / 0.88 | 0.70 / 0.81 | **0.51 / 0.53** | −0.14 |
| 2 | world | — | 0.90 / 0.86 | 0.84 / 0.83 | 0.60 / 0.58 | 0.62 / 0.67 | +0.05 |
| 2 | products | own | 0.98 / 0.99 | 0.86 / 0.92 | 0.68 / 0.79 | **0.61 / 0.71** | +0.06 |
| 2 | products | all | 0.98 / 0.99 | 0.86 / 0.92 | 0.70 / 0.81 | 0.54 / 0.64 | +0.01 |

| Finding | Reading |
|---|---|
| The best all-cell setup (1 frame, all horizons) is at chance near the ball at h8 | Its gains were a wider glow around the ball |
| With one frame, the state leans *backward* (contrast down to −0.32 at h2) | A persistent state remembers where the ball was: a trail |
| Two frames lean forward, but weakly (≤ +0.09) | Direction is in the frames, yet the cells barely use it |
| Missing: products of the two frames | Products are world × state; "was there (frame t−1), is here (frame t)" is never formed directly |

### What a local patch allows [#ceiling]

Frame products (`results/grid/motion.json`, `motion5.json`) added little: near h8 0.61 / 0.66 (3 × 3) and 0.62 / 0.63
(5 × 5), lean about 0. A ceiling check explains why: a small backprop conv net (5 × 5 or 3 × 3 over two frames,
two hidden layers of 32, Adam, 3 000 steps × 128 worlds) on the same patches and scores (scratch script, not kept):

| Model | h1 near | h2 near | h4 near, lean | h8 near, lean |
|---|---|---|---|---|
| Backprop net, 3 × 3 | 0.88 / 0.93 | 0.80 / 0.83 | 0.67 / 0.70, +0.04 | 0.55 / 0.71, +0.05 |
| Backprop net, 5 × 5 | 0.88 / 0.93 | 0.78 / 0.87 | 0.60 / 0.74, +0.20 | 0.52 / 0.71, +0.08 |
| Local cells, 2 frames, products (3 × 3) | 0.86 / 0.92 | 0.78 / 0.85 | 0.62 / 0.71, +0.05 | 0.61 / 0.71, +0.06 |
| The targets themselves | 1 | 1 | lean +1.08 | lean +1.32 |

| Finding | Reading |
|---|---|
| At h1 and h2 the local cells match the backprop net | They are at what a local patch allows; the light behind the ball at h1 is not a failure |
| At h4 and h8 nothing local leans forward (≤ +0.2 against +1.1 to +1.3) | The information isn't in any local patch: it has to travel through the field |

### Wake in the input [#wake]

The input is the frame held in a fading memory, m ← fade · m + frame (one channel, the ball leaves a wake).
Conv, 4 passes, 2 000 steps (`results/grid/wake.json`; without training noise `wake-clean.json`). Near h1 / h8,
lean at h1:

| Terms | Fade 0 | Fade 0.5 | Fade 0.7 | Fade 0.9 | Fade 0.5, no training noise |
|---|---|---|---|---|---|
| world | 0.83 / 0.58, 0.00 | 0.80 / 0.54, −0.13 | 0.66 / 0.50, −0.09 | 0.51 / 0.51, −0.01 | 0.81 / 0.53, −0.15 |
| products | 0.85 / 0.55, −0.07 | 0.73 / 0.52, −1.03 | 0.54 / 0.50, −0.32 | 0.52 / 0.50, −0.02 | 0.69 / 0.51, −0.95 |

| Finding | Reading |
|---|---|
| Every wake hurts, more as it lasts, with or without training noise | Not the noise: a fading amplitude is read as a fainter ball |
| The fields lean backward, strongly with products | A weighted sum gives a pixel at 0.5 half the credit of the ball: the trail lights up |
| A wake needs its own channel | "Now" and "remembered" must stay apart, as the two-frame input keeps them |

### Momentum: a wave-like state [#momentum]

The state update gains a second-order term: s ← (y + 1) / 2 + β (s − s_prev), clipped to [0, 1]. 2 frames, conv,
4 passes, 2 000 steps (`results/grid/wave.json`). Near score, lean:

| Terms | β | h4 | h8 |
|---|---|---|---|
| products | 0 | 0.62 / 0.70, +0.05 | 0.61 / 0.72, +0.06 |
| products | 0.3 | 0.60 / 0.72, +0.07 | 0.63 / 0.72, +0.06 |
| products | **0.6** | **0.67 / 0.75, +0.11** | **0.65 / 0.72, +0.05** |
| products | 0.9 | 0.65 / 0.71, +0.06 | 0.65 / 0.72, +0.05 |
| neighbors | 0 | 0.63 / 0.65, −0.05 | 0.56 / 0.65, 0.00 |
| neighbors | 0.6 | 0.65 / 0.73, +0.10 | 0.61 / 0.70, +0.04 |

Every β > 0 tilts the fields forward; 0.6 is best, slightly past the local backprop ceiling on the h4 near score.

### Two populations [#pair]

A is one local field whose target is its own next input (the ball in its pixel next frame); its hidden fields
are its state (with momentum 0.6) and its polarity, the error of its last estimate once the frame arrives,
(2x − 1 − y_prev) / 2. B is a local field per horizon reading either the frames (control), A's state and
polarity, or A's state alone; both have products and momentum 0.6. `scripts/pair.py`, `results/grid/pair.json`.

| B reads | h1 near, lean | h2 near, lean | h4 near, lean | h8 near, lean |
|---|---|---|---|---|
| frames | 0.84 / 0.91, +0.07 | 0.78 / 0.85, +0.18 | **0.67 / 0.75**, +0.11 | **0.65 / 0.72**, +0.05 |
| A's state and polarity | 0.81 / 0.86, +0.16 | 0.71 / 0.81, +0.21 | 0.64 / 0.70, **+0.23** | 0.62 / 0.69, **+0.13** |
| A's state only | 0.83 / 0.88, +0.15 | 0.71 / 0.81, +0.21 | 0.59 / 0.65, +0.19 | 0.59 / 0.68, +0.13 |

| Finding | Reading |
|---|---|
| Reading A doubles the forward lean (h4 +0.11 → +0.23, h8 +0.05 → +0.13) | The best lean so far, past local backprop (+0.20, +0.08): building on a forecast field carries direction further |
| Near scores drop slightly | B no longer sees the frames; it trades precision near the ball for reach |
| Polarity adds a little at h4 (near 0.59 → 0.64) | The signed error carries some of the direction |

### Frames and A together; a chain [#chain]

B reads four channels: the frames, A's state and polarity, or both (`results/grid/pair2.json`). A chain replaces B
with one link per horizon (1 → 2 → 4 → 8); each link reads the frames, the previous link's state and A's polarity
(`--chain`, `results/grid/chain.json`).

| Setup | h2 near, lean | h4 near, lean | h8 near, lean |
|---|---|---|---|
| B reads frames | 0.78 / 0.85, +0.18 | **0.67 / 0.75**, +0.11 | **0.65 / 0.72**, +0.05 |
| B reads A | 0.71 / 0.81, +0.21 | 0.64 / 0.70, **+0.23** | 0.62 / 0.69, **+0.13** |
| B reads both | 0.76 / 0.84, +0.10 | 0.64 / 0.71, +0.14 | 0.61 / 0.68, +0.07 |
| Chain | 0.76 / 0.84, +0.08 | 0.63 / 0.70, +0.12 | 0.60 / 0.67, +0.07 |

Given the frames, B (and every link) leans on them and loses A's lean; neither combination beats both parts.

### Rollout: A as a local simulator [#rollout]

First prototype of "push the hidden state toward the next state": A learns the one-step push from real frames
only; in tests it runs forward on its own estimates (only answers above 0 fed back as the ball), and the forecast
for h is the most lit state over the first h steps (`--rollout`, `results/grid/rollout.json`, `rollout-simple.json`).

| Setup | h1 near | h2 all | h4 all | h8 all |
|---|---|---|---|---|
| Momentum 0.6, 4 passes | 0.84 / 0.91 | 0.50 / 0.70 | 0.50 / 0.41 | 0.50 / 0.50 |
| Momentum 0, 1 pass | 0.79 / 0.88 | 0.50 / 0.95 | 0.50 / 0.69 | 0.50 / 0.60 |

From the second step on, every cell answers about +0.99: the rollout explodes. Rescaling each fed-back frame
to a peak of 1 (a global step, not kept) did not help either. A was never trained on frames without a clear ball,
so once a fed-back frame is faint or empty its answers are arbitrary: the earlier finding again (a one-step rule
trained on real frames breaks on its own outputs).

### Pushing a hidden world state [#push]

A hidden field h (one value per pixel in [0, 1]) is the model's picture of the world. Each frame nudges it,
h ← h + 0.5 (frame − h), so h is a memory. One pusher (a shared local population reading [h, h_prev], 3 × 3, with
h × h_prev products) rolls h forward 8 passes per step: h ← clip(h + d, 0, 1). In training every pass k learns
d toward d* = occupancy(t + k) − h, on h as it actually is; rarity weighting follows the occupancy. After the
rollout, h keeps the one-step-pushed state. Read-outs: h itself (forecast for k = brightest h over the first k
passes) and B (best local field) reading [h, h_prev]. `scripts/push.py`, `results/grid/push.json`.

| Read-out | h1 all, near | h2 near | h4 near, lean | h8 near, lean |
|---|---|---|---|---|
| h itself | 0.60 / 0.84, 0.58 / 0.76 | 0.57 / 0.77 | 0.56 / 0.60, +0.01 | 0.52 / 0.56, −0.01 |
| B reading h | 0.98 / 0.99, 0.85 / 0.89 | 0.77 / 0.82 | 0.63 / 0.69, +0.04 | 0.57 / 0.63, −0.02 |

| Finding | Reading |
|---|---|
| The rollout no longer explodes | Learning the push on h as it actually is keeps it stable, unlike the rollout trained on real frames only |
| h itself forecasts weakly, with no lean | The pushed state blurs into a blob rather than moving |
| B on h is close to B on the frames, slightly lower | h holds the frame's information, nothing more yet |

### A timeline per pixel [#timeline]

More values per pixel: h holds one channel per time offset, channel c = expected occupancy at t + c. The frame
nudges channel 0; one shared 3 × 3 pusher reads all channels and pushes each toward its occupancy, once per world
step. Forecast for k = brightest of channels 1..k. Variant: 3 extra channels for the past (t − 1..t − 3).
`scripts/push.py --timeline [--past 3]`, `results/grid/timeline*.json`.

| Channels | h1 all, near, lean | h2 near, lean | h4 near, lean | h8 near, lean |
|---|---|---|---|---|
| Now + 8 future | 0.86 / 0.90, 0.72 / 0.73, −0.48 | 0.61 / 0.62, −0.30 | 0.51 / 0.50, −0.15 | 0.51 / 0.50, −0.08 |
| + 3 past | 0.82 / 0.85, 0.70 / 0.72, −0.03 | 0.56 / 0.62, +0.11 | 0.52 / 0.54, +0.11 | 0.53 / 0.54, +0.11 |

| Finding | Reading |
|---|---|
| Future channels alone lean backward | Without a record of where the ball was, a channel lights wherever the ball is or just was |
| Past channels fix the sign of the lean | The pusher can now tell arriving from leaving; lean turns forward (+0.11) |
| Far horizons stay near chance | One 3 × 3 push per step moves a channel's ball by at most one pixel; far channels need many steps to fill |

### Competing pushers [#compete]

M pushers drive the same h. At each pixel the pusher with the lowest recent error (its one-step forecast against
the next frame, running mean at rate 0.1, smoothed over 3 × 3) gives the push, and only it learns there.
`scripts/push.py --pushers M`, `results/grid/compete{1,2,4}.json`.

| Pushers | h near h1, h4, h8 | h lean h4 | B near h4 |
|---|---|---|---|
| 1 | 0.58, 0.56, 0.52 | +0.01 | 0.63 |
| 2 | 0.60, 0.56, 0.53 | +0.01 | 0.62 |
| 4 | 0.61, 0.56, 0.52 | +0.01 | 0.62 |

| Finding | Reading |
|---|---|
| No gain from competition | Away from the ball every pusher's error is near zero, so winners are close to arbitrary and no pusher specializes by direction |

Variants on the same screen (`results/grid/compete4-world.json`, `wave{4,8}.json`):

| Variant | h near h1, h4, h8 | h lean h4 | B near h4 |
|---|---|---|---|
| 4 pushers, one winner per world | 0.61, 0.56, 0.52 | +0.00 | 0.62 |
| Wave, 1 pusher, stripes every 4 px | 0.58, 0.54, 0.54 | −0.02 | 0.62 |
| Wave, 1 pusher, stripes every 8 px | 0.55, 0.53, 0.54 | −0.01 | 0.62 |

| Finding | Reading |
|---|---|
| World winners: shares 0.50 / 0.01 / 0.25 / 0.25 | One pusher takes over each seed (rich get richer), no split by direction |
| Wave selection lowers h1 and adds no lean | Pushing only a stripe slows the push and does not carry the ball's motion |
| Same target, same input, own weights is not enough | Pushers need different roles (targets) to differ |

### Rise and fall [#roles]

Two pushers, the same model, different targets: rise learns the positive part of occupancy − h, fall the negative
part; h moves by both drives, no clipping. Update orders: together (both read the same h), sequence (fall reads
the h rise left), alternate (both push, one learns per world step, in turn). `scripts/push.py --roles --order X`,
`results/grid/roles-{together,sequence,alternate}.json`.

| Order | h near h1, h4, h8 | h lean h1, h4 | B near h4, h8 | B lean h4, h8 |
|---|---|---|---|---|
| 1 pusher (baseline) | 0.58 / 0.77, 0.56 / 0.60, 0.52 / 0.56 | −0.06, +0.01 | 0.63 / 0.69, 0.57 / 0.63 | +0.04, −0.02 |
| Together | same as baseline to two decimals | | | |
| Sequence | 0.51 / 0.82, 0.52 / 0.58, 0.54 / 0.59 | −0.16, +0.03 | 0.64 / 0.70, 0.63 / 0.70 | +0.06, +0.06 |
| Alternate | 0.67 / 0.75, 0.57 / 0.60, 0.52 / 0.55 | −0.05, +0.00 | 0.62 / 0.68, 0.58 / 0.63 | +0.03, −0.01 |

| Finding | Reading |
|---|---|
| Together equals one pusher | Two linear learners on the same input, summed, learn as one: their targets add back to occupancy − h |
| Sequence is the first push variant to help B far out | Fall sees rise's result, so the two really differ; B's h8 near rises 0.57 → 0.63, lean turns forward |
| Alternate improves h's own threshold at h1 only | Taking turns steadies learning a little, no lean |

Follow-ups (`results/grid/roles-seq{2,4}.json`, `roles-together-tanh.json`, `roles-seq-tanh.json`, `*-s7.json`):

| Variant | h near h1 | B near h4, h8 | B lean h4, h8 |
|---|---|---|---|
| Sequence, 2 rise → fall cycles per pass | 0.50 / 0.68 | 0.62 / 0.67, 0.57 / 0.64 | +0.02, +0.01 |
| Sequence, 4 cycles | 0.50 / 0.56 | 0.63 / 0.67, 0.57 / 0.66 | +0.03, +0.02 |
| Together, tanh on each drive | 0.55 / 0.75 | 0.63 / 0.69, 0.57 / 0.64 | +0.06, −0.01 |
| Sequence, tanh on each drive | 0.50 / 0.80 | 0.64 / 0.70, 0.56 / 0.63 | +0.05, −0.02 |
| New seed: 1 pusher | | 0.59 / 0.68, 0.60 / 0.63 | +0.04, −0.01 |
| New seed: sequence, 1 cycle | | 0.61 / 0.69, 0.62 / 0.69 | +0.08, +0.05 |

| Finding | Reading |
|---|---|
| Sequence with 1 cycle holds on a new seed | B's h8 near AUC 0.63 → 0.69 and a forward lean, on both seeds |
| More cycles lose it | Repeated rise → fall within a pass settles h toward the blurred mean again |
| tanh breaks the "together" symmetry but adds nothing; with sequence it removes the gain | Bounding the push is not what differentiates the two |

Order and feedback (`results/grid/roles-sequence-check.json`, `roles-fallfirst.json`, `roles-together-fb.json`,
`roles-seq-fb.json`). Feedback: each population reads the other's latest drive as a third input channel.

| Variant | h all h1 AUC, h2 | h near h1, h4 | B near h4, h8 | B lean h2, h8 |
|---|---|---|---|---|
| Rise → fall (rerun) | | | 0.64 / 0.70, 0.63 / 0.70 | +0.07, +0.06 |
| Fall → rise | 0.99, 0.90 / 0.98 | 0.51 / 0.91, 0.51 / 0.61 | 0.52 / 0.55, 0.50 / 0.53 | −0.45, −0.21 |
| Together + feedback | 0.84, 0.62 / 0.92 | 0.61 / 0.77, 0.57 / 0.60 | 0.62 / 0.69, 0.57 / 0.63 | +0.00, −0.02 |
| Rise → fall + feedback | 0.90, 0.61 / 0.91 | 0.59 / 0.79, 0.55 / 0.59 | 0.64 / 0.69, 0.62 / 0.70 | +0.02, +0.05 |

| Finding | Reading |
|---|---|
| Order matters | Whoever pushes last shapes h: fall last keeps h lean and B leans forward; rise last leaves a lit trail |
| Fall → rise makes h its best h1/h2 forecast so far | h near h1 AUC 0.91, all h2 balanced 0.90, but the lit trail turns B's lean strongly backward |
| Feedback of the other's drive adds nothing | Neither order gains from reading the other population's last push |

Alternating the order each world step (`--first swap`, `results/grid/roles-swap.json`): h near h1 0.62 / 0.79,
h4 0.52 / 0.55; B near h4 0.61 / 0.66, h8 0.61 / 0.68, lean h8 +0.04. A blend of the two orders, better than
neither: h loses fall → rise's sharpness, B loses some of rise → fall's far-horizon gain.

### A shared memory [#memory]

Back to basics. Rise and fall, the same model (3 × 3 shared field reading [frame, h] with frame × h products), own
weights and own training noise, one push per step. Sign targets: rise +1 where the ball enters within k steps,
fall −1 where it was within the last k steps. Both write h at their own rate, then a fixed divisive pool:
h ← relu(h + r_rise · mean relu(y_rise) − r_fall · mean relu(−y_fall)), h ← h / (1 + 5 × 5 mean of h). Rise's
estimate is the forecast. `scripts/memory.py`, `results/grid/memory-*.json`.

| Rates (rise, fall) | Mean h | Near h1 | Near h4 | Near h8 | Lean h1, h8 |
|---|---|---|---|---|---|
| Control: h hidden | – | 0.83 / 0.79 | 0.60 / 0.60 | 0.59 / 0.57 | −0.00, −0.00 |
| 0.5, 0 (rise only) | 0.030 | 0.81 / 0.81 | 0.60 / 0.57 | 0.60 / 0.63 | −0.35, +0.08 |
| 0.5, 0.25 | 0.019 | 0.83 / 0.80 | 0.60 / 0.55 | 0.59 / 0.53 | −0.17, −0.02 |
| 0.5, 0.5 | 0.015 | 0.83 / 0.79 | 0.60 / 0.58 | 0.59 / 0.57 | −0.02, +0.00 |
| 0.5, 1.0 | 0.001 | same as control | | | |
| 0.25, 0.5 | 0.001 | same as control | | | |

| Finding | Reading |
|---|---|
| h never fills; the pool never engages | Rise is lit only near the ball and fall's subtraction wipes what it writes; no pixel of h passes 0.5 |
| Rise alone turns h into a trail | Rise lights h near the ball, h stays lit after it leaves, and rise reads it back: a backward lean at h1 |
| Fall at or above rise's rate empties h | Subtracting erases everything, not just the trail, so the model falls back to the control |
| Nothing passes the control at h4 | The memory holds only rise's own past output, which says where the ball was, not where it goes |

Shunting write, bounded by itself (`--write shunt`, `results/grid/shunt-*.json`):
h ← h + r_rise · mean relu(y_rise) · (1 − h) − r_fall · mean relu(−y_fall) · h.

| Rates (rise, fall) | Mean h | Near h1 | Near h4 | Near h8 | Lean h1 |
|---|---|---|---|---|---|
| 0.5, 0 | 0.044 | 0.63 / 0.79 | 0.54 / 0.59 | 0.58 / 0.57 | +0.01 |
| 0.5, 0.5 | 0.045 | 0.66 / 0.80 | 0.55 / 0.60 | 0.58 / 0.56 | −0.01 |
| 0.5, 0.25 | 0.041 | 0.64 / 0.79 | 0.54 / 0.60 | 0.58 / 0.56 | −0.00 |
| 0.5, 1.0 | 0.059 | 0.72 / 0.80 | 0.56 / 0.59 | 0.59 / 0.56 | −0.03 |
| 0.25, 0.5 | 0.033 | 0.70 / 0.80 | 0.55 / 0.60 | 0.59 / 0.56 | −0.01 |

Self-consistent write (`--td 1 --write shunt`, `results/grid/td-*.json`): each population has one more output, its
write, learned toward its own mean estimate one step later; h is written from it. All four rate pairs (0.5/0,
0.5/0.5, 0.5/0.25, 0.5/1.0): mean h ≤ 0.002, scores equal to the control (near h4 0.59 / 0.61, h8 0.59 / 0.57).

| Finding | Reading |
|---|---|
| Shunting removes the trail but leaves a faint haze | Small positive rise outputs fill h everywhere at rate (1 − h); AUC equals the control, balanced accuracy drops with the shifted threshold |
| The self-consistent write writes nothing | The mean estimate is near −1 almost everywhere, so its rectified write is ~0 |
| No variant rewards a useful write | Every write is learned (or not) for the writer's own sake; nothing tells a write whether the reader gained from it |

Three-factor write (`--td 2 --write shunt`, `results/grid/tf-*.json`): in training each write is perturbed,
w = d + explore · noise; one step later, at the same pixel, it learns toward d + noise · (partner's usual error −
partner's error now), the usual error a running mean per pixel. A write is kept where the other population,
reading h, erred less than usual. Controls at 8 000 steps: h hidden (memory 0), and the same noisy writes with
the partner's error dropped (credit 0).

| Variant | Steps | Mean h | Near h1 | Near h4 | Near h8 | Lean |
|---|---|---|---|---|---|---|
| Rates 0.5 / 0.5, explore 0.5 | 2 000 | 0.63 | 0.76 / 0.80 | 0.59 / 0.62 | 0.55 / 0.60 | −0.00 |
| Explore 1.0 | 2 000 | 0.87 | 0.83 / 0.79 | 0.62 / 0.63 | 0.54 / 0.59 | −0.00 |
| Fall 0.25 | 2 000 | 0.71 | 0.78 / 0.80 | 0.59 / 0.62 | 0.58 / 0.60 | −0.00 |
| Fall 1.0 | 2 000 | 0.33 | 0.74 / 0.79 | 0.58 / 0.63 | 0.55 / 0.61 | −0.00 |
| Rates 0.5 / 0.5 | 8 000 | 0.96 | 0.82 / 0.89 | 0.63 / 0.64 | 0.62 / 0.63 | −0.01 |
| Control: h hidden | 8 000 | – | 0.83 / 0.79 | 0.58 / 0.63 | 0.57 / 0.58 | 0.00 |
| Control: credit 0 | 8 000 | 0.42 | 0.71 / 0.84 | 0.54 / 0.60 | 0.54 / 0.59 | −0.01 |

| Finding | Reading |
|---|---|
| The first shared-memory write that beats both controls | Near AUC h1 0.89 vs 0.79 / 0.84, h8 0.63 vs 0.58 / 0.59: the partner's error, not the noise, makes the write useful |
| h saturates (mean 0.96) | Writes learn to fill h; what remains is a sparse pattern of unlit pixels, the information h carries |
| Still no lean | The gain is sharper estimates around the ball, not direction |

What h holds, and a local capacity (`--cap f`: wherever the 5 × 5 mean of h exceeds f, the patch is scaled down
to f), 8 000 steps, `results/grid/tf-long.json`, `tf-cap025.json`, `tf-cap01.json`. h along the ball's line, mean
over the test, from 3 px behind to 12 px ahead:

| Variant | h behind → ahead | Near h1 | Near h4 | Near h8 | Lean |
|---|---|---|---|---|---|
| No cap | 0.98 → 0.93, smooth | 0.82 / 0.89 | 0.63 / 0.64 | 0.62 / 0.63 | −0.01 |
| Cap 0.25 | 0.19 flat | 0.83 / 0.89 | 0.62 / 0.66 | 0.61 / 0.64 | +0.00 |
| Cap 0.1 | 0.02 flat | 0.83 / 0.84 | 0.59 / 0.64 | 0.58 / 0.61 | +0.00 |

| Finding | Reading |
|---|---|
| h is flat along the ball's line | No trail, no hole, no bump: h holds nothing about where the ball is or was |
| The gain survives a cap of 0.25 and goes at 0.1 | It needs h near some fixed level, not any pattern in h |
| The three-factor gain is likely not information exchange | With h nearly constant, the frame × h products act as extra frame weights and change the NLMS step; the gain is probably a capacity or step-size effect of the read, not a message between populations |

### An adaptive medium [#medium]

A new base, 2026-12-18: the grid as an excitable medium. Each cell holds activity in 9 channels, tagged by the
direction it arrived from, and has its own links W[d, e]: how much activity that came from d passes on toward
neighbor e. Each step activity propagates along W = slow + fast, then the frame gates it (it survives only where
the frame is lit, plus a small fresh injection), and each lit cell holds activity 1 in all (`--unit`). Activity
that stays in its cell keeps its tag.

| Part | Rule |
|---|---|
| Fast links (within an episode) | Hebbian on the ball's path: dF[d, e] = 0.5 · a_prev[d] · frame_now[cell + e], fading 0.1 a step, budget 1 per (cell, d) |
| Slow links (across episodes) | Delta rule on the one-step estimate: dS[d, e] ∝ a_prev[d] · (frame − arrived activity) at cell + e; mean over worlds |
| Estimate for horizon k | The most activity arriving at a cell within k propagation steps, no frame gating |

Quick checks, seconds each (300–1 000 steps × 128 worlds, 4 seeds), `scripts/medium.py`,
`results/grid/medium-snap.json`, `medium-angles.json`. Near AUC and the line contrast (ahead − behind) / (ahead +
behind) at 2–3 px; noise in training only.

| Balls | Links | Straight-on vs other slow links | Near h1 | Near h4 | Near h8 | Lean h4 |
|---|---|---|---|---|---|---|
| 8 grid directions, 1 px a step | Uniform (diffusion) | – | 0.84 | 0.52 | 0.52 | 0.00 |
| 8 grid directions | Slow, 1 000 steps | 0.58 vs 0.06 | 1.00 | 1.00 | 1.00 | +0.88 |
| 8 grid directions, noise | Slow | 0.52 vs 0.06 | 1.00 | 0.99 | 0.99 | +0.87 |
| Any angle, 0.5–1 px | Uniform | – | 0.85 | 0.65 | 0.63 | 0.00 |
| Any angle | Slow, 1 000 steps | 0.19 vs 0.11 | 0.92 | 0.74 | 0.73 | +0.36 |
| Any angle, noise | Slow | 0.17 vs 0.10 | 0.92 | 0.73 | 0.71 | +0.32 |
| Any angle | Slow + fast | | 0.92 | 0.74 | 0.72 | +0.35 |

| Finding | Reading |
|---|---|
| The best far forecast and lean of the study, in seconds | Near h8 0.73 (best so far 0.70) and lean +0.36 (best so far +0.23); per-cell links, no backprop |
| Grid directions are solved outright | One-step direction tags carry the whole state of a grid-direction ball |
| Angled lines are the limit | At the pixel level an angled line mixes steps (up, up-right, up, …), so the last step alone does not tell the next |
| Fast path links add nothing yet | They are strengthened where the ball has been, behind it, and never used ahead |
| Three fixes were needed | Stays keep their tag; a lit cell holds activity 1 (the tag share survives); without them the slow links stayed uniform |

Two-step tags (`--order 2`): 81 channels per cell, one per pair of last two moves (d1, d2); a move e retags
activity (d2, e), a stay keeps its tag. Any angle, `results/grid/medium-order*.json`.

| Tags | Slow rate, steps | Near h1 | Near h4 | Near h8 | Lean h4 | With noise: near h8, lean h4 |
|---|---|---|---|---|---|---|
| One step | 5, 1 000 | 0.92 | 0.74 | 0.73 | +0.36 | 0.71, +0.32 |
| One step | 20, 1 000 | 0.91 | 0.72 | 0.71 | +0.44 | 0.71, +0.44 |
| One step | 5, 3 000 | 0.93 | 0.78 | 0.77 | +0.49 | 0.76, +0.49 |
| Two steps | 5, 1 000 | 0.93 | 0.72 | 0.70 | +0.15 | 0.69, +0.10 |
| Two steps | 20, 1 000 | 0.93 | 0.79 | 0.78 | +0.62 | 0.75, +0.54 |
| Two steps | 5, 3 000 | 0.94 | 0.79 | 0.78 | +0.54 | 0.75, +0.43 |

| Finding | Reading |
|---|---|
| Two-step tags give the best forecast and lean, once trained | Near h8 0.78, lean +0.62: two moves tell an angled line's mix of steps apart |
| They need about 4 × the learning | 9 × more channels, each updated less often; at rate 5 and 1 000 steps they trail one-step tags |
| One-step tags keep improving with training too | 0.77 at 3 000 steps: much of the angle limit was under-training |
| Noise costs two-step tags more | Lean +0.62 → +0.54 at rate 20; one-step tags barely change |

New seed (7), same configs, `results/grid/medium-order*-s7.json`: one step, 3 000 steps: near h8 0.77, lean
+0.49; two steps, rate 20: 0.78, +0.64. The result holds.

New worlds and blended tags (`--blend λ`: a move e retags activity λ · old mix + (1 − λ) · e, 9 channels). One
step and blended at rate 5, 3 000 steps; two steps at rate 20, 1 000 steps. `results/grid/medium-{bounce,
occluded,straight}-*.json`. Bounce: balls reflect off walls, episodes of 30–60 steps. Occluded: a band of 4
columns hides the ball; "hidden" is the AUC of the hidden cells, where only memory can help.

| World | Tags | Near h1 | Near h4 | Near h8 | Lean h4 | Hidden h4 | With noise: near h8, lean |
|---|---|---|---|---|---|---|---|
| Straight | Blended 0.25 | 0.93 | 0.80 | 0.79 | +0.57 | | 0.77, +0.56 |
| Straight | Blended 0.5 | 0.93 | 0.80 | 0.79 | +0.64 | | 0.78, +0.62 |
| Straight | Blended 0.75 | 0.93 | 0.80 | 0.79 | +0.68 | | 0.77, +0.65 |
| Bounce | Uniform | 0.85 | 0.64 | 0.62 | 0.00 | | |
| Bounce | One step | 0.93 | 0.78 | 0.76 | +0.46 | | 0.75, +0.45 |
| Bounce | Two steps | 0.93 | 0.78 | 0.76 | +0.56 | | 0.74, +0.50 |
| Bounce | Blended 0.75 | 0.93 | 0.79 | 0.76 | +0.65 | | 0.75, +0.62 |
| Occluded | Uniform | 0.76 | 0.59 | 0.58 | +0.01 | 0.59 | |
| Occluded | One step | 0.80 | 0.63 | 0.62 | +0.47 | 0.57 | |
| Occluded | Two steps | 0.80 | 0.64 | 0.63 | +0.57 | 0.59 | |
| Occluded | Blended 0.75 | 0.80 | 0.63 | 0.63 | +0.62 | 0.59 | |

| Finding | Reading |
|---|---|
| Blended tags are the best tag rule | 9 channels match two steps' forecast (near h8 0.79) and beat its lean (+0.68 vs +0.62), and hold up better under noise |
| Bounce costs almost nothing | Near h8 0.76 vs 0.79 straight; whether wall cells learn to reflect is not yet measured |
| No memory through the occluder | Hidden AUC stays at the uniform level (0.59): activity dies where the frame is dark, as expected |

A decaying echo (`--echo γ`): where the frame is dark, arriving activity carries on, × γ each step, instead of
being cut off. Blended tags 0.75, rate 5, 3 000 steps, `results/grid/medium-{occluded,straight}-echo*.json`.

| Echo γ | Occluded: hidden h1, h4, h8 | Occluded: near h4, lean h4 | Straight: near h8, lean h4 |
|---|---|---|---|
| 0 | 0.56, 0.59, 0.55 | 0.63, +0.62 | 0.79, +0.68 |
| 0.5 | 0.76, 0.72, 0.64 | 0.61, +0.56 | 0.77, +0.66 |
| 0.8 | 0.76, 0.71, 0.61 | 0.60, +0.36 | 0.73, +0.48 |
| 0.95 | 0.76, 0.70, 0.60 | 0.59, +0.24 | 0.72, +0.40 |

| Finding | Reading |
|---|---|
| A half-life of one step carries the ball through the occluder | Hidden AUC 0.59 → 0.72 at h4: the first memory without input |
| Longer echoes smear | Activity left behind piles up: the lean falls (+0.66 → +0.40 straight) and h1 leans backward |
| The echo costs little when nothing is hidden | Straight near h8 0.79 → 0.77 at γ = 0.5 |

More worlds, 2026-12-19. Blended tags 0.75, rate 5, 3 000 steps, training noise (test clean),
`results/grid/medium-{two,gravity,wave,reverse,brake,fast}*.json`. Two: two balls at once (near score and lean
around the first). Gravity: a constant downward pull, curved paths. Wave: a sine of 1.5 px across the line,
period 12 steps. Reverse: a sudden turn back after 4–13 steps. Brake: a steady pull against the first
direction, stopping after 6–13 steps, then speeding back. Fast: 1–2 px a step.

| World | Uniform: near h1, h8 | Learned: near h1, h4, h8 | Lean h4 | With echo 0.5: near h8, lean h4 |
|---|---|---|---|---|
| Straight (reference) | 0.84, 0.63 | 0.93, 0.78, 0.77 | +0.65 | 0.75, +0.65 |
| Two balls | 0.83, 0.63 | 0.93, 0.79, 0.77 | +0.62 | 0.74, +0.55 |
| Gravity | 0.83, 0.64 | 0.93, 0.82, 0.80 | +0.75 | 0.78, +0.67 |
| Wave | 0.84, 0.59 | 0.93, 0.78, 0.77 | +0.59 | 0.76, +0.58 |
| Reverse (sudden) | 0.83, 0.68 | 0.92, 0.76, 0.74 | +0.32 | 0.73, +0.21 |
| Brake (gradual) | 0.83, 0.75 | 0.96, 0.88, 0.83 | +0.05 | 0.81, −0.31 |
| Fast | 0.72, 0.59 | 0.78, 0.76, 0.76 | +0.50 | 0.75, +0.50 |

| Finding | Reading |
|---|---|
| Two balls, gravity and wave cost nothing | Separate signals travel side by side; curved and weaving paths are learned as well as straight ones (gravity best: a shared pull makes directions alike) |
| A sudden reversal halves the lean | Forecasts are right until the turn and wrong after it; the tags follow the new direction within a step or two |
| A gradual stop and return leaves no lean | The medium has no speed: activity always moves 1 px a step, so a slowing ball is passed by its own forecast; scores are high only because a slow ball stays near |
| Fast balls lose the next step | A ball that skips pixels lands where little activity arrived (h1 0.78); far horizons still hold |
| The echo only pays under occlusion | Everywhere else it leaves a trail: lower lean, a backward h1 |
| Speed is the gap | Brake and fast both point to it: tags hold direction, nothing holds speed |

### A control signal [#signal]

Every cell also gets a mode signal (one-hot): its links become W + B_m, B a learned offset per mode, with W
and B_m both learning from the same error (bias), or W_m, separate links per mode of which only the active
one learns (select). The forecast holds the current mode. World: a joystick ball, steered by 5 modes (stop,
up, down, left, right) that switch at random (15 % a step), stopping at walls, episodes of 40–80 steps.
Blended tags 0.75, rate 5, 3 000 steps, `results/grid/medium-joystick-*.json`.

| Signal | Near h1 | Near h2 | Near h4 | Near h8 | Lean h4 |
|---|---|---|---|---|---|
| Uniform links | 0.85 | 0.81 | 0.69 | 0.64 | 0.00 |
| None (links alone) | 0.98 | 0.96 | 0.90 | 0.85 | +0.76 |
| Bias: W + B_m | 1.00 | 0.99 | 0.96 | 0.88 | +1.00 |
| Select: W_m | 1.00 | 0.99 | 0.95 | 0.88 | +1.00 |

| Finding | Reading |
|---|---|
| The signal is used | Each cell learns how a mode moves activity: the next step becomes exact (1.00) and nothing is forecast behind |
| Far horizons are limited by the world | A mode switch every ~7 steps is unknowable in advance; h8 gains least |
| Bias and select tie | Separate links per mode need no shared part; offsets share what holds in every mode, which may matter when modes combine |
| The lean is shakier here | A stopped ball has no direction to measure ahead and behind from |

### Acting: the paddle [#paddle]

A ball falls from the top (±45°, bouncing off the side walls) to a 3 px paddle on the bottom row, moved by 3
modes (stay, left, right; 1 px a step). Ball and paddle share the one frame channel. The medium trains on
random modes (switching 15 % a step), as in the joystick world; then its links freeze and a policy picks the
mode each step. Score: the catch rate over 400 test steps, 128 worlds, 4 seeds. Blended tags 0.75, rate 5,
3 000 steps, `results/grid/medium-paddle-*.json`.

| Policy | How it picks the mode |
|---|---|
| Plan (option 1) | Split the activity into own and world (below); try plans "a mode for j steps, then stay" over 16 steps; take the plan whose own forecast lies most under the world's forecast |
| Learned (option 2) | A linear layer from all cells' estimates to the 3 modes, learned by REINFORCE from catch (+1) or miss (−1), eligibility trace 0.9, 2 000 steps |
| Known | Plan, told that the bottom row is own (reference) |
| Random, stay, chase | References; chase moves toward the ball's column, from the world's truth |

| Signal | Plan | Learned | Random | Stay | Chase |
|---|---|---|---|---|---|
| Bias | 0.84 (0.67 noisy) | 0.18 | 0.18 | 0.17 | 1.00 |
| Select | 0.88 (0.75 noisy) | 0.17 | 0.18 | 0.17 | 1.00 |
| None | 0.17 | 0.16 | 0.18 | 0.17 | 1.00 |

Own vs world: forecasts are linear in the activity, so each lit cell can be rolled out alone. A cell's share of
own activity is how far its forecast 4 steps ahead differs between modes, scaled so that 1 = modes send it to
disjoint places.

| Variant | Plan (noise 0) | Reading |
|---|---|---|
| Squared sum of the whole forecast, one mode held | 0.16 | The paddle's own activity dominates; holding a mode for 16 steps runs it into a wall |
| Own = links that differ between modes | 0.22 | Too soft: noisy per-mode offsets make the ball look controlled too |
| Own = soft share of the forecast spread | 0.13 | Paddle leftovers stay in the world part; the plan parks under them |
| Own = share ≥ 0.5 (crisp) | **0.84** | Adopted |
| Crisp, 8-step spread | 0.65 | Noise in the ball's forecast grows with the horizon |
| Known own (bottom row) | 0.95 (0.90 noisy) | The forecast itself is good enough to catch |

| Finding | Reading |
|---|---|
| The medium is a usable world model | Told what is its own, the plan catches 95 % with no learned policy |
| Telling self from world is the gap | With one channel, own = what the modes move; this works crisply (0.84–0.88) but leaks at walls (left = stay there) and at the bottom row, where the paddle's links also move the ball |
| Select ≥ bias here | Separate links per mode separate the paddle more cleanly; bias offsets carry the same ball noise in every mode |
| Training noise costs 10–20 points | Noisier links blur the own/world split |
| The linear layer does not learn | At chance for rates 0.001–0.5 and 4 000 steps. The rule itself works: on hand features (ball left / under / right of the paddle) it reaches 1.00, but on the raw frame it also fails (0.16–0.25). "Where the ball lands relative to the paddle" is not linear in a one-channel map |
| Centered offsets fail | Making B_m learn only each mode's departure from the mean drifts without bound under the clamp (links ~10¹²) |

Options for the learned route: feed the layer the plan's values per mode (it then learns a weighting, not the
comparison), or a hidden layer.

#### Depth: a nonlinearity per step [#squash]

The medium is linear in its activity, so a k-step rollout collapses into one linear map: no depth. A
nonlinearity on each cell's arriving total (its tag mix kept) makes k rollout steps act as k layers with shared,
local weights. `--squash tanh`: the total becomes tanh(total). `--squash coin`: tanh(total + cross), cross =
total² − Σ channel², the part from activity arriving with different tags at once (streams that meet), so
meetings add superlinearly. `results/grid/medium-{joystick,paddle-*}-{tanh,coin}.json`.

| Run | None | Tanh | Coin |
|---|---|---|---|
| Joystick, near h4 / h8 (bias) | 0.96 / 0.88 | 0.96 / 0.89 | 0.96 / 0.89 |
| Paddle plan, bias | 0.84 (0.67) | 0.42 (0.61) | 0.50 (0.54) |
| Paddle plan, select | 0.88 (0.75) | 0.45 (0.61) | 0.58 (0.58) |
| Paddle known, select | 0.97 | 0.95 (0.88) | 0.96 (0.87) |
| Paddle learned layer | ~0.17 | ~0.17 | ~0.17 |

Brackets: trained with noise.

| Finding | Reading |
|---|---|
| Forecasts survive both | The nonlinearity costs nothing on the joystick, and the known-own plan stays at 0.95 |
| The own/world split breaks | It rolls each lit cell out alone and adds the results; with a nonlinearity, lone rollouts no longer add up |
| Depth alone does not help the readout | The estimate-fed layer stays at chance: a coincidence in the forecast under the held mode says nothing about which way to move |

#### A layer fed the plans' values [#weigh]

`weigh`: the same REINFORCE layer, fed the 11 plans' values (scaled to the world's best) instead of the
cells' estimates. Select, no squash, clean.

| Learn steps / rate | Weigh | Plan (argmax) |
|---|---|---|
| 300 / 0.05 | 0.41 | 0.89 |
| 300 / 0.5 | 0.53 | |
| 1 000 / 0.05 | 0.57 | |

| Finding | Reading |
|---|---|
| The layer learns from plan values | 0.41–0.57 vs 0.17 from the estimates: the comparison was what it lacked |
| It stays below the argmax | Values differ by small margins; a softmax layer needs large weights to compare them sharply, and REINFORCE grows them slowly |

#### A value learned from reward [#value]

The plan's score is learned instead of fixed: each plan's forecast gives inputs per cell (mean over its 16
steps); a value, one weight per cell and input plus a constant, learns by TD(λ) from catch (+1) and miss (−1)
(γ 0.95, λ 0.9, steps normalized by the trace's size, 20 % random modes while learning, 1 000 steps); the test
takes the best-valued plan. No own/world split, except in the reference. Select, clean.

| Value input per cell | Catch | Reading |
|---|---|---|
| lin: forecast total | 0.16 | As expected: linear in ball and paddle separately, it can only learn a place for the paddle |
| coin: total + cross term | 0.17 | With blended tags the paddle alone has a large cross term that changes with the plan; the meeting is buried |
| sq: total + its square | 0.16 | The paddle's own energy swamps the ball × paddle term |
| known: paddle forecast × ball forecast (reference) | 0.37 | The rule learns when the meeting is given, but slowly: 256 separate weights vs the fixed planner's one (0.97) |

| Finding | Reading |
|---|---|
| The goal can come from reward | Only once the input exposes the meeting of own and world |
| One channel hides the meeting | Every single-channel proxy failed; this is the own/world split again |
| Per-cell values are data-hungry | Sharing the weight across cells would learn what the fixed planner assumes, from reward |

#### Ownership learned over time [#body]

A body map, learned during training: each cell compares its one-step prediction with the links of the mode
actually taken against links averaged over modes. Ownership = running average of (error without the mode −
error with it) / (error without it), clamped 0..1 (rate 0.01). The plan then uses this map as own, with a
cutoff (`--crisp`). `results/grid/medium-paddle-body-*.json`.

| Body map | Rows 0–14 | Bottom row, middle | Bottom row, columns 1 / 14 |
|---|---|---|---|
| Select, clean | 0.00 | 0.94–0.97 | 0.30 / 0.41 |
| Select, noisy | 0.00 | 0.73–0.84 | 0.06 / 0.11 |
| Bias, clean | 0.00 | 0.94–0.97 | 0.00 / 0.10 |

| Plan's own | Select clean | Select noisy | Bias clean | Bias noisy |
|---|---|---|---|---|
| Body map, soft | 0.22 | | 0.20 | |
| Body map ≥ 0.5 | 0.14 | | 0.14 | |
| Body map ≥ 0.1 | **0.78** | 0.25 | 0.24 | 0.14 |
| Bottom row, told (reference) | 0.97 | 0.88 | 0.95 | |

| Finding | Reading |
|---|---|
| The body map is learned cleanly | Exactly the paddle's row, zero elsewhere, with no hand assignment |
| It misses cells next to the walls | Column 1 stays lit whether the paddle stays or moves at the wall: knowing the mode never helps predict that pixel, though the activity there is the paddle's |
| The plan is fragile to any leak | The paddle's activity grows in the rollout; a few percent of it left in the world part outweighs the ball's faint forecast |

Source credit (`--source`): each pixel's error gain credited to the cells whose activity arrived there, by
share. Columns 1 / 14 recover (0.83 / 0.86, select clean) but the outermost columns 0 / 15 drop to ~0 and row 14
picks up 0.02–0.09. Plan at cutoff 0.1: select 0.63 (0.18 noisy), bias 0.25 (0.15 noisy). Every map leaves some
edge cell short, and the plan's split turns that into a leak. Stopped here: the split itself is a hand-built
step to drop (`results/grid/medium-paddle-source-*.json`).

Runtime: training 3 000 steps ≈ 17 s; planning ≈ 0.085 s a step (11 plans of 16 steps, sequential;
batching them was slower: it gathers ~117 MB of links per step). A plan screen at `--noise 0` takes ~40 s.

## Limits [#limits]

- Screen only: 4 seeds, not confirmed on new seeds.
- The target is computed from the known path, so cells learn at once instead of h steps later.
- About 23 ms per step for 512 worlds (16 weight groups × 32 worlds); a 4-variant screen of 4 000 steps takes
  about 90 s.

## Reproduce [#reproduce]

```bash
python scripts/grid.py --name stage1           # stage 1 screen, all four variants
python scripts/grid.py --low -1 --plain        # the cell as first agreed
python scripts/grid.py --frames 2 --hidden 16 --name hidden   # random hidden cells
python scripts/local.py --name local2          # local fields: all variants in one batch
python scripts/pair.py                         # two populations: A predicts its next input, B reads A
python scripts/push.py                         # a pusher rolls a hidden world state forward
```

Use the GPU environment's Python ([guide](/guide#gpu)).

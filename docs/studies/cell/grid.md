---
title: Grid study
description: "A grid of sign cells, one per pixel and horizon, learns when a ball is about to enter its pixel. Plan and working assumptions for the new direction: pre-tanh learning toward fixed sign targets, familiarity bounds as an out-of-distribution signal, noise in training only, own weights per cell on the GPU."
date: 2026-12-16
level: [Cell]
tags: [ball, surprise, novelty, gpu, plan]
---

# Grid study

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

## Limits [#limits]

- Screen only: 4 seeds, not confirmed on new seeds.
- The target is computed from the known path, so cells learn at once instead of h steps later.
- About 3 minutes per variant: the GPU waits on a Python loop of one step per world.

## Reproduce [#reproduce]

```bash
python scripts/grid.py --name stage1           # stage 1 screen, all four variants
python scripts/grid.py --low -1 --plain        # the cell as first agreed
```

Use the GPU environment's Python ([guide](/guide#gpu)).

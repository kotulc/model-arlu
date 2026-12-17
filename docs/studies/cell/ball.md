---
title: Ball worlds
description: "A grid of sign cells, one per pixel and horizon, learns when a ball is about to enter its pixel. Plan and working assumptions for the new direction: pre-tanh learning toward fixed sign targets, familiarity bounds as an out-of-distribution signal, noise in training only, own weights per cell on the GPU."
date: 2026-12-16
level: [Cell]
tags: [ball, surprise, novelty, gpu, plan]
---

# Ball worlds

A new direction, and a fresh start. A grid of simple cells watches a ball cross a square world. Each cell learns to
anticipate when the ball is about to enter its own pixel. It also signals when the input looks unfamiliar.

![A ball crosses the grid; target cells lie ahead of it; each cell sums the frames into a drive and outputs a graded estimate and a surprise](/_assets/diagrams/ball-cell.svg "inline")

## Summary [#summary]

| Item | State |
|---|---|
| Status | Planned; stage 1 being built |
| Code | `arlu/balls.py` (worlds), `arlu/field.py` (cells, torch), `scripts/ball.py` (study) |
| First question | Can one sign cell per pixel and horizon anticipate a straight ball, and does its surprise mark unseen inputs? |

## Working assumptions [#assumptions]

| Assumption | Detail |
|---|---|
| Noise | Gaussian input noise in training only; fresh every step and pixel; σ drawn per episode |
| Targets | Fixed signs: T = +1 if the ball enters the cell's pixel within h steps, else −1 |
| Learning | Error on the drive, before the tanh: e = T − d. It pulls the drive back on overshoot, so seen inputs settle at \|d\| ≈ 1 |
| Estimate | Graded output y = tanh(d) |
| Familiarity | Deviation δ = \| \|d\| − 1 \|; short-term bound β = running mean of δ on training inputs |
| Surprise | s = δ / β, an output for downstream use; it does not gate learning. Above 1 means unfamiliar |
| Weights | Own weights per cell; shared (translation) weights as the control |
| Hardware | Tensors shaped (batch, channel, *space), so grids extend to volumes; GPU first |

Known limit: the drive is one projection of the input. A cell sees novelty only along the directions its weights
read, and an unseen input can land on \|d\| ≈ 1 by chance. Stacks of cells per input (later) give more projections.

## The cell [#cell]

| Step | Rule |
|---|---|
| Read | x = frame t (one-frame) or frames t and t−1 (two-frame), all pixels, plus noise while training |
| Drive | d = w · x + b |
| Outputs | Estimate y = tanh(d); surprise s = δ / β |
| Long-term learning | w ← w + η (T − d) x, once the target is known (h steps later) |
| Short-term learning | β ← β + κ (δ − β), with κ ≫ η |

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
| Surprise | δ / β marks unseen inputs | Surprise higher on unseen speeds and on two balls than on seen episodes | Familiarity needs more than one projection |
| Rare targets | The delta rule copes with rare +1 targets | Positives are caught (balanced accuracy well above 0.5) | Weight the rare sign, or change the error |

## Scoring [#scoring]

| Item | Detail |
|---|---|
| Test | Fresh episodes, free-running: no noise, no learning, no truth |
| Estimate | Balanced accuracy of sign(y) against T, and AUC of y, per horizon |
| Surprise | Mean surprise on unseen episodes (unseen speed, second ball) over seen ones |
| Yardsticks | Always −1 (balanced accuracy 0.5); best linear fit on the same inputs, offline |
| Seeds | Screen on a few, confirm on new seeds |

## Plan [#plan]

| Step | Delivers |
|---|---|
| 1 | Straight world and the cell field on the GPU; the stage 1 tests |
| 2 | Live page: ball, target, estimate and surprise per horizon, with scores; replays recorded runs |
| 3 | Bounce, wave and reversal worlds |
| 4 | Stacks of cells per input with wave-like selection, layers, pooling into larger cells, control-signal bias (to be specified) |
| 5 | 3D trajectory (volumes) and paddle |

## Results [#results]

None yet.

## Reproduce [#reproduce]

```bash
python scripts/ball.py   # planned: stage 1 tests on the straight world
```

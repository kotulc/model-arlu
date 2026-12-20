---
title: Grid study
description: "A grid of cells learns to forecast a ball. Sign cells, local fields and pushers reached their limit; an adaptive medium, activity flowing along learned direction-tagged links, forecasts and leans ahead in seconds, takes a control signal, and plans catches when told what is its own. Open: interaction between streams, and reward as a learned signal."
date: 2026-12-16
level: [Cell]
tags: [ball, medium, forecast, control, acting]
---

# Grid study

A ball moves across a 16 × 16 grid. Each pixel's cells forecast whether the ball enters it within h ∈ {1, 2, 4,
8} steps. Distilled 2026-12-20; every run is in the [full log](/archive/studies/grid-log).

## Summary [#summary]

| Item | State |
|---|---|
| Model | The [medium](/models/medium): activity flows along learned, direction-tagged links per cell |
| Best forecast | Near AUC h8 0.79, lean +0.68 (straight); per-cell links, delta rule, no backprop, seconds |
| Control | A mode signal as link offsets: joystick h4 0.90 → 0.96, next step exact |
| Acting | Plans catch 0.88–0.97 when own vs world is known; no general way to tell them apart yet |
| Open | Interaction between streams, and reward as a signal the cells learn to predict ([next](#next)) |
| Code | `arlu/balls.py` (worlds), `scripts/medium.py` (medium, signal, paddle); earlier stages `scripts/{grid,local,pair,push,memory}.py` |

## Setup [#setup]

| Item | Detail |
|---|---|
| Worlds | Straight, bounce, occluded, two balls, gravity, wave, reverse, brake, fast, joystick, paddle |
| Training | 128 worlds per step (4 seeds × 32), noise on the frames, 1 000–3 000 steps |
| Test | Fresh clean episodes, learning off, free-running |
| Near score | AUC over cells within 3 px of the ball, where ahead vs behind decides |
| Lean | (ahead − behind) / (ahead + behind), mean estimate 2–3 px from the ball; +1 = all ahead |

All-pixel scores hide direction: one wrong pixel behind the ball costs under 1 %. Near score and lean are the
measures that count.

## The path [#path]

| Stage | Idea | Best near h8 / lean h4 | Lesson |
|---|---|---|---|
| Sign cells | One tanh cell per pixel and horizon, all pixels in | all-pixel AUC 0.86 (shared map) | Linear cells add frames; direction is an AND ("there, then here") |
| Local fields | 3 × 3 patches, neighbors' estimates, products, passes | 0.71 / +0.05 | At what a local patch allows (backprop ceiling 0.71 / +0.08): the information must travel |
| Momentum, two populations | A forecast field read by a second | 0.69 / **+0.23** | Building on a forecast carries direction further |
| Pushers | A hidden state rolled forward; competition; rise and fall | 0.70 / +0.06 | Same target and input, own weights, is not enough to differ; order matters |
| Shared memory | Two populations write one field | 0.63 / 0.00 | Gains were step-size effects; the field held nothing about the ball |
| **Medium** | Activity along learned, tagged links | **0.79 / +0.68** | Routing is learnable from the next frame alone |

## The medium [#medium]

Activity, tagged by the move that brought it, passes along each cell's own links; the frame gates it; links
learn by the delta rule toward the next frame. Forecast for h = the most activity reaching a cell within h free
steps. Details: [medium](/models/medium).

| Setup | Near h1 | Near h8 | Lean h4 |
|---|---|---|---|
| Uniform links (diffusion) | 0.85 | 0.63 | 0.00 |
| One-step tags | 0.93 | 0.77 | +0.49 |
| Two-step tags (81 channels) | 0.93 | 0.78 | +0.62 |
| **Blended tags 0.75** (9 channels) | 0.93 | **0.79** | **+0.68** |
| Grid directions only | 1.00 | 1.00 | +0.88 |

| World | Near h8 | Lean h4 | Reading |
|---|---|---|---|
| Bounce, two balls, gravity, wave | 0.76–0.80 | +0.59 to +0.75 | Separate streams travel side by side; curves are learned |
| Occluded | 0.63 | +0.62 | Hidden cells at chance: activity dies where the frame is dark |
| Occluded, echo 0.5 | 0.61 | +0.56 | Hidden h4 0.59 → 0.72: a one-step half-life carries the ball through |
| Reverse (sudden) | 0.74 | +0.32 | Right until the turn |
| Brake, fast | 0.76–0.83 | +0.05 to +0.50 | **No speed**: activity moves 1 px a step |

| Finding | Reading |
|---|---|
| Three details made the links learn | Stays keep their tag; each lit cell holds activity 1; slow learning averaged over worlds |
| Tags are state, links are knowledge | History in the tag (blended) beats more channels |
| Fast Hebbian path links add nothing | They strengthen behind the ball |
| Echo pays only under occlusion | Elsewhere it leaves a trail |
| Gaps | Speed; memory without input beyond an echo |

## A control signal [#signal]

Each cell also receives a one-hot mode. Bias: links = S + B_m, both learning from the same error. Select: own
links per mode. Joystick world: a ball steered by 5 modes switching at random.

| Signal | Near h1 | Near h4 | Near h8 | Lean h4 |
|---|---|---|---|---|
| Uniform | 0.85 | 0.69 | 0.64 | 0.00 |
| None | 0.98 | 0.90 | 0.85 | +0.76 |
| Bias | 1.00 | 0.96 | 0.88 | +1.00 |
| Select | 1.00 | 0.95 | 0.88 | +1.00 |

Cells learn how each mode moves activity; far horizons are limited by switches no one can know. Making the bias
offsets learn only each mode's departure from the mean drifts without bound under the clamp: dropped.

## Acting: the paddle [#paddle]

A ball falls to a 3 px paddle on the bottom row moved by stay / left / right; ball and paddle share the one frame
channel. The medium trains on random modes, then freezes; a policy picks the mode. Catch rate (random 0.18,
stay 0.17, chase from the truth 1.00).

| Policy | Catch | Reading |
|---|---|---|
| Plan, told the bottom row is own | **0.95–0.97** | The medium's forecasts are good enough to act on |
| Plan, own from the spread of lone-cell rollouts (≥ 0.5) | 0.84–0.88 | Works while the medium is linear |
| Plan, own from a learned body map | 0.78 | The map is clean but misses wall cells; any leak parks the paddle |
| Linear layer on the cells' estimates (REINFORCE) | 0.17 | A linear readout can't compare ball and paddle in one channel |
| Linear layer on the plans' values | 0.41–0.57 | Learns a weighting, not a sharp comparison |
| Value from reward (TD), per-cell inputs | 0.16–0.37 | Only learns when the meeting of own and world is given (0.37) |
| Plan with tanh or coincidence per step | 0.42–0.61 | Forecasts hold (known 0.95) but lone rollouts no longer add up |

The plan: split the activity into own and world, roll own out under each plan (a mode for 1, 2, 4, 8, 16
steps, then stay), and take the plan whose own forecast lies most under the world's.

| Finding | Reading |
|---|---|
| The medium is a usable world model | 95 % catches from its forecasts alone, once own is known |
| Telling own from world is the recurring gap | Every route (split, body map, values, readouts) needed it, and each fix added a hand-built step |
| The root: no interaction | The medium only adds streams; "ball meets paddle" can't happen inside it, so it was rebuilt outside |
| Ownership can be learned | Per cell, how much knowing the mode cuts the one-step error: exactly the paddle's row |
| Depth in time needs a nonlinearity | A linear rollout is one linear map however long; tanh or coincidence per step keeps forecasts intact |

## Lessons [#lessons]

| Lesson | Evidence |
|---|---|
| Information must travel through the medium, not be read from a patch | Local fields stop at the backprop ceiling; the medium passes it |
| Learn the routing from the next frame; forecast by running forward | Delta rule on links; free rollout gives every horizon at once |
| Keep state (tags) and knowledge (links) apart | Tags record what just happened, links what usually happens next |
| A resource limit keeps state readable | Each lit cell holding 1 made the links learn |
| Control enters as link offsets | Cells learn what each mode does to the dynamics |
| Acting needs interaction | Superposed streams can't express a meeting, a catch, or a bounce |
| Quick screens decide | Seconds to a minute per idea; long runs only for winners |

## Next [#next]

Agreed direction, 2026-12-19: interaction in the medium, with reward as a signal the cells learn to predict.

| Part | Proposal |
|---|---|
| Signals | Frame (per cell), mode (one-hot) and reward (scalar), all seen by every cell |
| Dynamics | As now: links S + B_m, delta rule toward the next frame |
| Reward | Each cell learns weights V[d, d′] on its co-activity a_d · a_d′ (pairs of tags present at once), by the same delta rule, toward the next reward |
| Multi-step | No TD: roll the medium out under a mode and sum the predicted reward along the way |
| Acting | Take the plan whose rollout predicts the most reward; no split, no hand-built score |
| Control | Reward weights on activity alone (linear), expected at chance |
| Stage 2 | Co-activity also changes the outflow, L = S + B_m + Σ a_d′ Q[d′, d, e], so outcomes like a bounce can be forecast |

Open points: whether reward should also act on the links (proposed: no); whether blended tags blur the pairs;
speed in the medium.

## Reproduce [#reproduce]

```bash
python scripts/medium.py --unit --blend 0.75 --slow-rate 5 --steps 3000 --variants slow diffuse   # straight
python scripts/medium.py --world joystick --signal bias --unit --blend 0.75 --slow-rate 5 --steps 3000
python scripts/medium.py --world paddle --signal select --modes 3 --unit --blend 0.75 --slow-rate 5 \
    --steps 3000 --crisp --noise 0 --policies plan known random stay chase
```

Use the GPU environment's Python ([guide](/guide#gpu)). Results: `results/grid/`.

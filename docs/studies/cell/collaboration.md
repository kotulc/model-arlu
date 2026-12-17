---
title: Cells working together
description: "What a cell optimizes, what it passes on, and which roles one template cell can take: trajectories along a series, one local rule applied again and again, keepers at many time scales, values read from rollouts, and the dynamics that let a group look ahead. Includes baselines, a failed fresh start, and where the literature already stands."
date: 2026-12-16
level: [Cell, Circuit]
tags: [collaboration, memory, time, td, theory]
---

# Cells working together

A step back from populations, to the basic theory: what does each cell optimize, what does it tell other cells,
and how do a few cells split a prediction between them? Code: `scripts/chain.py`, `scripts/baselines.py`,
`arlu/unit.py`.

## Summary [#summary]

| Question | Answer so far |
|---|---|
| What does a cell optimize? | Its error against one target that arrives later: the truth, another cell's later output (TD), or another cell's error |
| What should pass between cells along time? | **Trajectories**: two successive states. One state loses direction after a few links |
| Why does depth help? | Cells with a short reach, applied in a series, extend each other's reach |
| Can predicting cells remember? | No: learning to predict erases the past. **Keeping is a separate role** |
| One cell type or several? | One template cell, **differentiated** by its time constant, learning rate, and target source |
| Can local signals set a cell's type? | Identical cells do differentiate, but not yet reliably; types that keep changing upset their readers |
| Do the roles assemble by themselves? | Not yet. Drawn cells beat a reservoir only slightly: no target asks them to look further than one step |
| What do local dynamics need to look ahead? | **Internal time faster than the world, with sharp steps**: exact delays plus one fast sweep per frame double the ball's h3 (0.16 → 0.37) |

## Yardsticks [#yardsticks]

The twelve puzzles, scored free-running (20 seeds each).

| Model | Passed |
|---|---|
| Current model ([circuit](/models/circuit), a population) | 0.99 |
| GRU, 12 cells, trained online by errors over the last 8 steps | 0.88 |
| GRU, 96 cells (best of three learning rates) | 0.79 |
| Two-layer network over the last 8 inputs, no state | 0.58 |
| **A fresh base unit** (one network: reader targets, recruitment, a budget) | 0.45 |

The fresh unit failed for three reasons, each a lesson: wishes vanish at small random weights (fixed by sharing the
needed change by weight, with targets bounded); without tolerance the weights chase the truth, so online error looks
right while the frozen network is wrong; and about 40% of starts die with a saturated answer. Tolerance, the
answer's slope-free error, and selection among draws are conditions for stability, not arbitrary patterns.

## Roles of one template cell [#roles]

| Role | Time constant | Learns | Target | Found in |
|---|---|---|---|---|
| Predictor | Short | Yes | The next frame | Rollouts |
| Keeper | Drawn across a spread | No | None | Time-cell bank |
| Hidden part of a rule | Short | Yes | Its reader's error with the sign of use | Shared rules |
| Value | Short | Yes | Its own later output plus the event (TD) | Sparse drive |

## Results [#results]

R² on an unseen stretch with learning off, at horizons 1, 3, 6 steps ahead; 20 seeds on one random stream.

| Test | Finding | Numbers |
|---|---|---|
| Trajectory input | Two frames instead of one | Ball h1 0.44 → 0.89; waves h3 0.10 → 0.54 |
| TD against delayed truth | Equal in the end, slower; fails without trajectories; needs 1 step of memory instead of K | Ball h3 at 4,000 steps 0.47 against 0.67 |
| Local rollout | Cells reach 3 pixels, read the two previous frames of the series | 0.89 / 0.71 / 0.48, close to whole-frame cells (0.89 / 0.70 / 0.49); slightly below on new seeds |
| One rule for every horizon | Learned from real frames only | **0.89 / 0.72 / 0.50**; h6 0.40 against 0.19 at 4,000 steps |
| | Learned from its own predictions | Collapses: −0.24 |
| One rule for every pixel | Needs depth **and** summed steps | 0.78 → 0.89 / 0.66 / 0.34 with 2 hidden cells, summed |
| Own expectation as memory | Partial, unstable | Ball h1 0.59 → 0.50 with training |
| Bank of traces (rates 0.5, 0.8, 0.95) | One memory serves both worlds | Waves h6 −0.47 → 0.73; ball unchanged |
| Value of a sparse event | Read from rollouts, not frames | 0.47 against −0.11; TD(λ) no help |
| Keeper rates by local signal | Identical cells spread (0.45 / 0.61 / 0.77), but end below fixed rates; a critical period is not confirmed | Waves h3: fixed 0.83, critical 0.70, adapting 0.62 |

## Assembly [#assembly]

`scripts/group.py`: at every pixel 8 template cells with drawn time constants and roles (predict the next frame,
predict another cell's next output, or keep), reading their neighbourhood now and one step ago. Probes read the
group and are taught by the truth; the hand-wired results are the ceiling.

| Group | Waves h1 / h3 / h6 | Ball h1 / h3 / h6 | Ball value |
|---|---|---|---|
| None (probes read the frame) | 0.80 / 0.09 / −0.04 | 0.44 / 0.02 / 0.03 | −1.01 |
| Reservoir (no cell learns) | 0.90 / 0.62 / 0.29 | 0.66 / 0.09 / 0.06 | −0.32 |
| Roles drawn, a third each | 0.91 / 0.66 / 0.42 | 0.71 / 0.13 / 0.07 | 0.20 |
| Learners only | 0.92 / 0.73 / 0.61 | 0.72 / 0.14 / 0.07 | 0.21 |
| *Hand-wired* | *0.94 / 0.83 / 0.73* | *0.89 / 0.71 / 0.50* | *0.47* |

- Settling 3 or 6 times per step changes nothing (ball 0.65 / 0.13 / 0.06): reach is not what is missing.
- The cells' targets ask for one step ahead only, so nothing carries news from far away. The hand-wired series
  supplied that demand by its structure.
- Every cell has a time constant, so a separate keeper role adds nothing here.

Two ways to create the missing demand, both failed on the ball:

| Added | Waves h1 / h3 / h6 | Ball h1 / h3 / h6 | Ball value |
|---|---|---|---|
| Drawn discounts: cells predict a discounted future, horizons 1–20 | 0.92 / 0.71 / 0.56 | 0.58 / 0.10 / 0.05 | −0.11 |
| Readers' errors with the sign of use, on top of own targets | 0.92 / 0.72 / 0.51 | 0.73 / 0.15 / 0.07 | 0.24 |
| Readers' errors only | Diverges | 0.44 / 0.02 / 0.03 | −0.33 |

Drawn traits, targets at many time scales, and feedback from readers do not make a series form. Asked for news
from far away, a cell settles on an average when its neighbours carry none: demand without a channel.

## Coordination dynamics [#dynamics]

`scripts/dynamics.py`: one mechanism at a time added to the learning group (`scripts/group.py` options), about a
minute each. Ball, R² at h1 / h3 / h6 and the value; base: learners 0.72 / 0.14 / 0.07, value 0.21.

| Mechanism | Ball h1 / h3 / h6 | Value | Finding |
|---|---|---|---|
| Gain toward criticality (cell-to-cell ×0.5 to ×8) | Reservoir ×8: 0.43 / −0.67 | −0.58 | Nudges spread (growth 0.5 → 1.07), but activity loses the ball (match 0.47 → 0.04); learners ignore gain |
| Adaptation (slow variable subtracted) | 0.77 / 0.16 / 0.07 | 0.25 | Small gain; no anticipation appears |
| Lateral inhibition | 0.73 / 0.15 / 0.07 | 0.21 | No effect |
| Long-range links (1–4 random far pixels) | 0.65–0.70 / 0.15 / 0.07 | 0.01–0.17 | News reaches the whole strip; reservoir h3 0.09 → 0.17, learners unchanged |
| Fast sweeps (2–6 internal steps on own guesses) | 0.65–0.71 / 0.13–0.17 | ≤ 0.13 | Guesses too blurry to iterate |
| Drawn delays (exact frame 1–3 steps ago per cell) | 0.79 / 0.15 / 0.07 | 0.22 | Sharper step; reservoir h1 0.66 → 0.83 |
| **Delays + 1 sweep + adaptation** | **0.81 / 0.37 / 0.09** | 0.26 | First real gain at h3; more sweeps hurt |
| *Hand-wired rollout* | *0.89 / 0.71 / 0.50* | *0.47* | |

- **Light cone:** with one local update per frame, news travels one pixel per step, as fast as the ball. No local
  dynamics can forecast 3 steps ahead without internal steps faster than the world (theta sequences) or long links.
- **Necessary, not sufficient:** iterating needs a sharp step. The sweep's guess of frames t+1..t+4 correlates
  0.58 / 0.07 / 0 / 0 without delays and 0.64 / 0.37 / 0.18 / 0.04 with them.
- The guess is the mean of the cells that predict the next frame; slow, leaky cells blur it (the best one-step
  reader reaches 0.81). Untried: guess from fast cells only, or the one-step reader's forecast as the sweep's frame.

## Confirmed on new seeds [#confirmed]

`scripts/confirm.py`: an unused random stream, paired by seed; B − A with its standard error.

| Claim | A | B | B − A | B wins |
|---|---|---|---|---|
| Two frames beat one (ball h1) | 0.44 | 0.88 | +0.44 ± 0.00 | 20/20 |
| Two frames beat one (waves h3) | 0.18 | 0.55 | +0.37 ± 0.05 | 20/20 |
| Bank of traces beats the frame before (waves h3) | 0.24 | 0.81 | +0.57 ± 0.09 | 20/20 |
| Value from rollouts beats frames | −0.11 | 0.33 | +0.44 ± 0.05 | 19/20 |
| Pixel rule: summed beats mean steps (ball h3) | 0.46 | 0.66 | +0.20 ± 0.02 | 20/20 |
| One rule for all horizons (ball h6) | 0.42 | 0.48 | +0.06 ± 0.02 | 14/20 |
| Hand-picked rates beat a log-uniform draw (waves h3) | 0.71 | 0.81 | +0.10 ± 0.05 | 16/20 |
| Learning group beats reservoir (ball h1) | 0.66 | 0.71 | +0.05 ± 0.00 | 20/20 |
| TD equals truth in the end (ball h3) | 0.69 | 0.68 | −0.01 ± 0.00 | 0/20: slightly worse |
| Local rollout equals whole frames (ball h6) | 0.47 | 0.42 | −0.05 ± 0.02 | 5/20: slightly worse |
| Critical period beats adapting throughout (waves h3) | 0.71 | 0.67 | −0.05 ± 0.04 | 10/20: **not confirmed** |
| Learning group beats reservoir (waves h3) | 0.69 | 0.70 | +0.01 ± 0.04 | 8/20: **not confirmed** |

## What failed [#failed]

- Learning a shared rule from its own predictions.
- Pooling a shared rule's steps by their mean: a rare object is averaged away.
- Rates drawn uniformly, redrawn by use, or adapted without end.
- Eligibility traces where rollouts already look ahead.

## Where the literature stands [#literature]

| Finding here | Known as | Note |
|---|---|---|
| Bank of traces at several rates | Laplace-transform memory, time cells (Shankar & Howard) | Leaky integrators form the transform of the past; an inverse gives sequential time cells. A future timeline is built by shifting it |
| Value read from rollouts | Successor representation (Stachenfeld et al., 2017) | Value = predicted future states × reward; learned by TD |
| Every cell predicts a later signal | General value functions, Horde, nexting (Sutton, Modayil, White) | Thousands of predictions learned in parallel, in real time; GVF networks use them as hidden state |
| Credit over time without stored history | e-prop (Bellec et al., 2020) | Local eligibility traces × a learning signal; close to backprop through time |
| Learning from the present only | Streaming deep RL (Elsayed et al., 2024) | No replay, no batches, no target networks; instability, not samples, is the obstacle |
| Drawn, differentiated time constants | Neural heterogeneity (Perez-Nieves et al., 2021) | Mixed time constants help learning; learned ones end up log-normal, as in the brain |
| One local rule repeated over a grid | Neural cellular automata (Mordvintsev et al., 2020) | Self-organizing growth and repair from one local rule |
| Renewing unused cells | Continual backprop (Dohare et al., 2024) | Plasticity lasts only if diversity keeps being injected |

What seems new here: putting these into one template cell with drawn traits, local wiring, and no stored
experience, and asking whether the roles assemble on their own.

## Open questions [#questions]

- What wiring makes rollouts, keepers, and values **assemble**, rather than being laid out by hand?
- Can a sharper sweep (fast cells, or the readers' forecast) carry a rollout past 3 steps?
- How can a local signal set a cell's type reliably: a critical period, a longer-sighted signal, or a draw?
- Do these findings carry over to hidden states, logic, and acting (the puzzles and tiny worlds)?

## Limits [#limits]

- Two small worlds: two sine waves, and a ball on 12 pixels.
- Results tables: one random stream per study; differences under about 0.03 are ties.
- Waves at 6 steps are fragile: most variants lose ground with more training.
- Confirmation covers the claims above on one more stream of 20 seeds.

## Reproduce [#reproduce]

`python scripts/chain.py STUDY` with STUDY one of `direct`, `local`, `trajectory`, `shared`, `keeper`, `drive`,
`bank`, `deep`, `value`, `pool`, `prototype`. Baselines: `python scripts/baselines.py gru 12 0.01`; fresh unit:
`python scripts/units.py 24`. Assembly: `python scripts/group.py 1`; confirmation: `python scripts/confirm.py 1`.
Dynamics: `python scripts/dynamics.py STUDY` with STUDY one of `gain`, `slow`, `sweep`, `links`, `both`, `delays`,
`"delay sweep"`.

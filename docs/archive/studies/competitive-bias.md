---
title: Competitive Cell - Bias and Decay Options
description: "No bias, a fixed random bias, or a learned bias, and weight decay in the scratch cell's form (the scratch cell moved to a z target with normalization), compared on control, temporal association, traits, regimes, and populations. A learned bias wins everywhere it matters; decay only hurts."
date: 2026-12-09
model: v3
tags: [single-unit, population, comparison, control, temporal]
---

# Competitive cell: bias and decay options

> **Archived.** The current model is described under [Models](/models).

Follow-up to [v2](/archive/studies/competitive-v2) on the minimal [competitive
cell](/archive/models/competitive). Two open questions: how a cell holds a resting drive
without input, and whether the scratch cell's decay term helps once it, too, targets `z`
with normalization.

## Summary [#summary]

| Question | Answer |
|---|---|
| Best bias | **Learned.** Resting drive exact in every background (levels R² 1.0 clean, 0.60 without), best temporal basis without a tonic floor, most diverse receptive fields |
| Fixed random bias | Helps over none, worse than learned: the resting drive is only right by chance |
| Does a learned bias make pacemakers? | No. In silence it approaches the threshold from below and never crosses it; the cell stays silent but primed |
| Decay (`c\|e\|w`) | Hurts at every strength tried. At the scratch cell's rate (`c` 1) cells fade to silence and control fails |
| Scratch cell on a `z` target with normalization | Equals the competitive cell plus decay `c` ≈ 1: the decay collapses it. Nothing in the scratch cell is worth keeping beyond what the competitive cell has |

## Options [#options]

```math
z = w\cdot x + b,\qquad \dot b = \eta\,\frac{R^2\,(T-z)\,\beta}{\varepsilon+R^2\max(q,\ \|x\|^2+\beta^2)}
```

```math
\dot w = \eta R^2\Big(\frac{(T-z)\,x}{\varepsilon+R^2\max(q,\ \|x\|^2+\beta^2)} - c\,|T-z|\,w\Big)
```

| Option | Setting | Note |
|---|---|---|
| none | `b = 0`, `β = 0` | Current minimal cell |
| fixed | `β = 0`; `b` log-uniform in [1/6, 1.2] per cell (0.5 for single cells) | v3's bias range |
| learned | `β = 1` (a constant input of 1), `b` starts at 0 | No new parameter |
| decay 0.1 / 1 | `c` 0.1 / 1 | `c` 1 matches the scratch cell's absolute rate (`η c` = 0.0075 /s at η 0.01) |
| learned + decay 1 | both | |

## 1. Control [#control]

Held-out R² of `z` against `T`, readout η 0.1 (tasks as on the [model
page](/archive/models/competitive#control)).

| Levels | Clean | Noise 0.1 | Noise 1.0 | Sparse | Tonic |
|---|---|---|---|---|---|
| none | 0.40 | 0.93 | 0.91 | 0.60 | 1.00 |
| fixed | 0.72 | 0.98 | 0.90 | 0.83 | 1.00 |
| **learned** | **1.00** | **1.00** | **0.92** | **1.00** | **1.00** |
| decay 0.1 | 0.34 | 0.84 | 0.88 | 0.50 | 0.99 |
| decay 1 | −2.04 | −1.56 | −0.14 | −1.92 | −0.98 |
| learned + decay 1 | 0.63 | 0.55 | 0.02 | 0.60 | 0.45 |

- Gap (resting) drive, clean: none 0.00, fixed 0.17, learned **0.50** (target 0.5). Pattern
  levels are exact for none, fixed, learned.
- Track (no gaps) is 0.98–1.00 for none, fixed, learned in every background except noise 1.0
  (0.86–0.87).
- Decay pulls every level toward 0 (decay 0.1: 1.8 → 1.61), and `c` 1 leaves weights near 0.

## 2. Temporal association [#temporal]

Readout R² at lags 1 / 2 / 4 s, 200 hidden cells; the option applies to hidden and readout
cells alike.

| Option | Tonic floor 0.1 + noise 0.02 | Noise 0.1 only |
|---|---|---|
| none | 0.51 / 0.39 / 0.25 | 0.26 / 0.09 / 0.00 |
| fixed | 0.44 / 0.32 / 0.18 | 0.38 / 0.23 / 0.13 |
| **learned** | **0.52 / 0.39 / 0.26** | **0.40 / 0.28 / 0.13** |
| decay 0.1 | 0.45 / 0.33 / 0.21 | 0.16 / −0.01 / −0.16 |
| decay 1 | ≤ 0 | readout collapses (z = 0) |
| learned + decay 1 | 0.19 / 0.15 / 0.04 | 0.20 / 0.13 / 0.04 |

- A bias stands in for the tonic floor: without it, noise alone gives a weak basis.
- Fixed random biases above about 0.8 make some hidden cells fire on noise; that costs
  accuracy with a tonic floor.

## 3. Traits and regimes [#traits]

10×10 traits, η 0.01, no noise / with noise:

| Trait | none | fixed 0.5 | learned | decay 0.1 | decay 1 | scratch (original) |
|---|---|---|---|---|---|---|
| Novelty, first 10 s | 0.68 / 0.75 | 0.80 / 0.83 | 0.68 / 0.75 | 0.68 / 0.75 | 0.66 / 0.72 | 0.71 / 0.74 |
| Habituated | 0.04 / 0.05 | 0.05 / 0.06 | 0.04 / 0.05 | 0.04 / 0.04 | 0.01 / 0.02 | 0.32 / 0.32 |
| New half / familiar return | 0.50 / 0.10 | 0.54 / 0.15 | 0.49 / 0.11 | 0.50 / 0.09 | 0.42 / 0 | 0.22 / 0.30 |
| Familiar after 10 min rest | 0.14 / 1.0 | 0.22 / 1.0 | **0.69** / 0.91 | 0 / 1.0 | 0 / 1.0 | 0 / 0.44 |
| Oddball rare / frequent | 1.0 / 0.71 | 1.0 / 0.89 | 1.0 / 0.87 | 1.0 / 0.46 | 0 / 0 | 0.67 / 0.89 |
| Firing to the cycle, last minute | 0.24 / 0.67 | 0.47 / 0.69 | 0.52 / 0.69 | 0.19 / 0.51 | 0 / 0.13 | 0.37 / 0.73 |

| Regime, 100 synapses | none | fixed 0.5 | learned | decay 1 |
|---|---|---|---|---|
| Silent background: firing | 0 | 0 | 0 | 0 |
| Intermittent signal on silence: firing at signal | 0.46 | 0.56 | **0.75** | 0 |
| Intermittent on noise: firing at signal / background | 0.95 / 0 | 0.76 / 0 | 0.91 / 0 | 0 / 0 |
| Noise-only background: firing | 0.05 | 0.03 | 0.03 | 0 |

- **A learned bias primes rather than paces.** In silence `z = b` approaches 1 but never
  crosses it, so the cell stays silent at rest and any input then fires it. That is why
  familiarity fades over a silent rest (0.69 after 10 min), as noise already did.
- Decay forgets in silence, like the original scratch cell, and at `c` 1 silences the cell.

## 4. Populations [#population]

200 random cells (rates ×/÷ 2), 10×10 stimulus blocks, with noise unless noted. Decoding is
leave-one-out over five cycled patterns, from firing / from mean `z`.

| Population | Decode firing / z | Receptive-field similarity | Rest-block firing | Drive in rest blocks |
|---|---|---|---|---|
| baseline (v3) | 1.00 / 1.00 | 0.80 | 0.07 | 0.93 |
| scratch (original) | 1.00 / 0.97 | 0.86 | 0.08–0.14 | 0.86–0.91 |
| none | 0.93 / 0.97 | 0.45 | 0 | 0.48–0.51 |
| fixed | 0.97 / 0.97 | 0.20 | 0.01–0.02 | 0.78–0.81 |
| **learned** | 0.97 / 0.97 | **0.15** | 0 | 0.54–0.78 |
| decay 0.1 | 0.93 / 0.87 | 0.45 | 0 | 0.42–0.47 |
| decay 1 | 0.60 / 0.53 | 0.69 | 0 | 0.15–0.38 |
| Clean input: none / fixed / learned | 0.73 / 1.00, 1.00 / 1.00, 0.97 / 1.00 | 0.02 / 0.05 / 0.07 | 0 | 0 / 0.52 / 0.44–0.82 |

- **A bias de-correlates receptive fields** (0.45 → 0.15). The bias absorbs the drive shared
  by every input, so weights keep what differs between patterns. v3 and the scratch cell
  converge on one shared field (0.80–0.86).
- **Drive carries more than firing.** Without noise, firing decodes 0.73 for the cell
  without bias while `z` decodes 1.00.
- Responses remain close to one-dimensional in every model (participation ratio 1.0–1.35).
- Identical cells (no random parameters): decoding from `z` 0.97 for none, fixed, learned;
  firing 0.80–0.87.

## Recommendation [#recommendation]

| Decision | Recommendation |
|---|---|
| Bias | Adopt the learned bias (a constant input of 1): no new parameter, one extra weight |
| Decay | Drop. It fights the target at every strength tried |
| Scratch cell | Retire as a separate candidate: on a `z` target with normalization it reduces to the competitive cell plus decay |
| Open | Familiarity is erased by rest in silence (learned bias) or noise (every option); response dimensionality is still about 1 |

Adopted 2026-12-09: learned bias in `arlu/competitive.py`; decay, fixed bias, and the scratch
cell retired. See the [competitive cell](/archive/models/competitive).

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Control | `python scripts/target.py bias` | `results/competitive-iter/target-bias.json` |
| Temporal | `python scripts/target.py bias-delay` | `target-bias-delay.json` |
| Traits, regimes | `python scripts/screen.py traits-bias`, `space-bias` | `traits-bias.json`, `space-bias.json` |
| Populations | `python scripts/compare_population.py bias` | `results/competitive/population-bias.json` |
| Options | Ran as `arlu/competitive.py` parameters `learn_b`, `b0`, `decay`, since removed; the suites above no longer exist | |

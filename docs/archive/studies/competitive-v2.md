---
title: Competitive Neuron v2 - Hysteresis, Power Memory, and Learning a Target Drive
description: "Hysteresis and a remembered input power fix the first version's chatter and noise learning. Moving the target from the fatigued drive to the intended drive turns the cell into an accurate learner of control signals (tracking R² 0.99) and restores stimulus-specific novelty. Temporal association through a hidden layer of self-regulating cells reaches about 4 s."
date: 2026-12-09
model: v3
tags: [single-unit, population, comparison, control, temporal]
---

# Competitive neuron v2: hysteresis, power memory, and learning a target drive

> **Archived.** The current model is described under [Models](/models).

Follow-up to the [first comparison](/archive/studies/competitive). Two fixes, a rerun of the full
comparison, then iteration toward a new use: a cell that learns an arbitrary target drive (a
control signal) from noisy input.

## Summary [#summary]

| Question | Answer |
|---|---|
| Do the two fixes work? | Yes. A real rhythm (period independent of step size), no firing on noise in mixed input, weights 8× smaller over 4 h |
| What still fails under self-regulation? | Noise-only input still teaches a slow bias (+0.03 per hour), and there is no stimulus-specific adaptation |
| Can the cell learn a control signal? | Yes, once the target applies to the intended drive `z` rather than the fatigued drive `R z`: R² 0.99 tracking a nonlinear function of a drifting latent, 0.89 on pattern-specific levels |
| Temporal association? | Only through a hidden layer of heterogeneous rhythmic cells: R² 0.53 / 0.30 / 0.16 at lags of 1 / 2 / 4 s when hidden cells also target `z`. Plastic recurrence makes it worse |
| What can be removed? | Competition `β` and decay `λ`: no measurable effect on any test, in either target space |
| Best single design | Target on `z` in every role: the most accurate control, stimulus-specific adaptation, and the best temporal basis. It gives up sustained firing to familiar input |

## Model changes [#changes]

| Change | Form | Parameters |
|---|---|---|
| Hysteresis | Firing starts at `d ≥ 1`, stops below `1 − h` | +1 (`hyst`, 0.05) |
| Remembered input power | `q̇ = ρ (‖x‖² − q)`; update normalized by `ε + R² max(q, ‖x‖²)` | none (reuses `ρ`); +1 state per cell |
| Target on the intended drive (option) | `e = R (T − z)` instead of `T − d`; the same rule otherwise | none (`on_z` flag) |

`max(q, ‖x‖²)` scales updates on weak input (noise alone) by the remembered signal power, and
never exceeds a normalized LMS step when strong input arrives suddenly.

## 1. Rerun of the comparison [#rerun]

![Last 20 s of drive and firing under persistent signal](/_assets/competitive-v2/traces.png)

| 100 synapses | v1 | v2 | baseline (v3) |
|---|---|---|---|
| Persistent: onsets per minute, interval CV | 993, 1.18 (chatter) | 78, 0.20 | 20, 0.47 |
| Onsets per minute at `h` 0.0005 / 0.125 | 19,539 / 124 | 70 / 50 | — |
| Extended 4 h: firing on background | 0.26 | 0 | 0.08 |
| Extended: largest weight; drift per hour | 2.34; 0.20 | 0.28; 0.03 | 0.35; 0.06 |
| Extended: background weight at 1 / 4 h | 1.33 / 2.25 | 0.12 / 0.21 | 0.29 / 0.29 |
| Rhythm on the 10×10 half field: interval (CV) | 0.04 s chatter | 1.2 s (0.02) | 2.4 s (0.03) |
| Population: receptive-field similarity | 0.71 | 0.31 | 0.80 |

![Mean signal and background weights over 4 h](/_assets/competitive-v2/weights.png)

- Windows of 0.1–10 s still match per-step integration (≤ 1e-4); no case diverged.
- Unchanged: no stimulus-specific novelty (new half 0.24 vs familiar 0.26), 2 s flashes never
  habituate, competition and decay are inert, fast learning (η ≥ 0.3) still runs away on
  persistent input (weights 5–19, 75% inhibitory).

## 2. Where the target applies [#space]

The rule is normalized LMS on `z` with error `e/R`. A target on `d` therefore asks `z` to
reach `T/R`: as the cell fatigues, it raises its weights to compensate. That is the source of
compensatory growth, and it makes any target above threshold for longer than a firing episode
unreachable. Applying the target to `z` (`e = R (T − z)`) removes the compensation; the
resource then only gates output.

| Held-out test, learning off | Target on d, η 0.01 / 0.1 | Target on z, η 0.01 / 0.1 |
|---|---|---|
| Levels: four patterns → drives 0.4, 0.8, 1.3, 1.8 (R²) | 0.63 / 0.29 | 0.79 / **0.89** |
| Track: drive = 1 + 0.6 sin(3π s), latent s drifting (R²) | −0.11 / −0.66 | 0.88 / **0.99** |
| Track: largest weight | 0.24 / 2.87 | 0.13 / 0.14 |

Under self-regulation (`T` = threshold) the two spaces give different cells:

| Trait (10×10, no noise) | baseline (v3) | Target on d | Target on z |
|---|---|---|---|
| Novelty, first 10 s | 0.54 | 0.72 | 0.68 |
| Habituated, after 300 s | 0.32 | 0.27 | 0.03 |
| New half after habituation / familiar return | 0.41 / 0.41 | 0.28 / 0.25 | **0.49 / 0.05** |
| Familiar after 10 min rest | 0.45 | 0.73 | **0.10** |
| Oddball: rare / frequent | 0.91 / 0.44 | 1.0 / 0.99 | **1.0 / 0.66** |
| Learned inhibitory synapses (noise protocols) | 8–22% | 0–5% | 5–19% |
| With noise: familiar after 10 min rest | 1.0 | 1.0 | 1.0 |

- A `z` target makes familiar input settle just under threshold, so a new pattern bursts and
  a familiar one stays quiet. Stimulus-specific adaptation and the oddball response come back
  from learning alone, with no per-synapse resources.
- Its cost is the "never silent" trait: familiar input fires about 3% of the time.
- Background noise during rest erases familiarity in every model: under a threshold target,
  noise-only input teaches a bias up to threshold.
- `β = λ = 0` scores within seed noise of the full rule here as well.

## 3. Temporal association [#temporal]

A single cell has no memory beyond its resource. A hidden layer of self-regulating cells
(target on `d`) can supply one:

| Hidden background | Hidden response after a cue | Basis dimensions |
|---|---|---|
| Noise only | Burst, then a slow recovery of noise-driven firing: one shape for every cell | 1.0–1.2 |
| Tonic floor 0.1 + noise 0.02, random hysteresis | Rhythmic cells whose phase the cue resets; periods differ across cells | 3.0 |

Readout cell on 100–300 hidden cells (tonic background, heterogeneous rates ×/÷ 8,
hysteresis 0.02–0.5); target 1.5 for 1 s at a lag after a 0.5 s cue, 0.5 otherwise:

| Lag | Direct readout | Hidden 100–300, η 0.1 | Ridge ceiling, hidden 100 |
|---|---|---|---|
| 0 s | 0.46 | 0.64–0.73 | — |
| 1 s | ≈ 0 | 0.29–0.31 | 0.68 |
| 2 s | ≈ 0 | 0.16–0.22 | 0.43 |
| 4 s | ≈ 0 | ≈ 0 | 0.24 |

Hidden layer of 200, same background, by hidden target space and recurrence (ridge ceiling;
online readout, target on z, η 0.1 at 1–2 s and 0.03 at 4 s):

| Hidden cells | Firing | Ridge 1 / 2 / 4 / 8 s | Online readout 1 / 2 / 4 s |
|---|---|---|---|
| Target on d | 0.43–0.48 | 0.62 / 0.43 / 0.21 / 0.05 | 0.30 / 0.19 / 0.02 |
| Target on z | 0.19–0.25 | **0.86 / 0.62 / 0.26 / 0.14** | **0.53 / 0.30 / 0.16** |
| Plastic recurrence, 5–20% (either space) | 0.14–0.42 | 0.24–0.59 at 1 s, ≤ 0.09 at 4 s | — |

- Hidden cells with a `z` target fire less and more selectively, and their phases carry
  timing better.
- Plastic recurrence hurts at every density and scale tried. With a `d` target its weights
  run away (up to 35); with a `z` target they stay below 0.6.
- Reach is still short. Timing diffuses with noise, so beyond about 4 s nothing remains.

## Recommended design and open decisions [#design]

One rule for every cell:

```math
d = R\,w\cdot x,\qquad y:\ 0\to1\ \text{at}\ d\ge1,\ 1\to0\ \text{below}\ 1-h,\qquad
\dot R=\rho(1-R)-\gamma y
```

```math
\dot w=\eta\,\frac{R^2\,(T-w\cdot x)\,x}{\varepsilon+R^2\max(q,\|x\|^2)},\qquad
\dot q=\rho\,(\|x\|^2-q)
```

| Role | Target `T` |
|---|---|
| Self-regulating (hidden, basis) | The threshold, 1 |
| Control (readout) | The control signal |

- Parameters: η, ρ, γ, `h` (+ ε). Competition `β` and decay `λ` are dropped (6 → 4).
- Adopted 2026-12-09: `arlu/competitive.py` is now this minimal rule. See the [competitive
  cell](/archive/models/competitive) for its rerun across noise levels and lags, and
  [drive-tracking candidates](/archive/models/candidates) for the direction it serves.

| Decision | Options |
|---|---|
| Self-regulating target space | `z` (recommended): novelty, familiarity, best basis, near-silent on familiar input; `d`: sustained rhythm, no stimulus-specific adaptation, worse basis |
| Noise-only learning | Accept (bounded, slow); slower power memory; or a lower target when input is weak |
| Temporal reach | Fixed (non-plastic) recurrence, a second hidden layer, more cells, or an input trace (a per-synapse state the spec excludes) |

## Reproduce [#reproduce]

| Part | Command |
|---|---|
| Comparison | `python scripts/compare_cells.py all`, `python scripts/compare_population.py`, `python scripts/compare_plots.py competitive competitive-v2` |
| Self-regulation screens | `python scripts/screen.py fixes`, `space`, `traits-space` |
| Temporal basis diagnostics | Dev scripts in the session scratchpad (basis scan, recurrence); not in the repo |
| Target tasks | `python scripts/target.py readout`, `space`, `delay`, `delay-z` |
| Records | `results/competitive/` (v2), `results/competitive-v1/`, `results/competitive-iter/` |

These commands ran on the v2 rule (with `β`, `λ`, `on_z`), which was replaced before any
commit. The `space`, `traits-space`, `readout`, `delay`, and `delay-z` suites no longer exist;
their records remain.

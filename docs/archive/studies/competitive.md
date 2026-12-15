---
title: Resource-Modulated Competitive Neuron vs v3 and the Scratch Cell
description: "At its provisional parameters the competitive neuron keeps its weights bounded on steady input but does not support the central hypothesis: weights do not differentiate, the cell slowly learns background noise, and its firing is chatter at threshold rather than a rhythm. Population-level differences between the three models are small: in every model, feedforward cells converge on one shared receptive field."
date: 2026-12-09
model: v3
tags: [single-unit, population, comparison, stability]
---

# Resource-modulated competitive neuron vs v3 and the scratch cell

> **Archived.** The current model is described under [Models](/models).

An experimental neuron whose only state is its weights and one cell resource. It is compared
with the [v3](/archive/models/v3) baseline and the scratch cell (`arlu/scratch_cell.py`), one cell at a
time and in populations, on the specification's experiments, the ablations, and the v3 trait
suite.

**Follow-up:** [v2](/archive/studies/competitive-v2) adds hysteresis and remembered input power, then
learns target drives.

## Summary [#summary]

| Question | Answer at the provisional parameters |
|---|---|
| Stable weights? | Yes on steady input. With gaps in the signal, background weights keep growing for 4 h and more |
| Differentiated weights? | No. Signal weights end at or below background weights; no inhibitory synapses form except when everything collapses |
| Self-regulated timing? | No rhythm and no bursts. The cell chatters at threshold, with onsets every ~4 steps at any step size. The rate it averages to follows `ρ/γ (1 − R)` exactly |
| Mechanisms that matter | Resource modulation (activation and plasticity). Competition only damps background firing; decay and the sign of competition change almost nothing |
| Versus v3 | Loses stimulus-specific novelty, oddball contrast, flash habituation, rhythm, and memory through silence. Comparable on raw capacity AUC, but by response differences of 1–2% |
| Population level | All three models converge on a shared receptive field and are nearly one-dimensional. Diversity comes only from random intrinsic parameters. v3 alone has decorrelated spontaneous activity |

## Setup [#setup]

| Item | Value |
|---|---|
| Models | `competitive` (`arlu/competitive.py`, specification defaults: θ 1, η 0.01, ρ 0.05, γ 0.1, β 0.2, λ 0.001, ε 0.01); `baseline` (v3 defaults); `scratch` (`arlu/scratch_cell.py` defaults) |
| Shared interface | `arlu/cells.py`; batched steps match each model's own step exactly (`tests/test_competitive.py`) |
| Ablations | `fixed-R` (plasticity with R = 1; error still uses the modulated drive), `no-competition` (β 0), `no-decay` (λ 0), `signed` (β e x̄) |
| Noise protocols | Signal on a quarter of the inputs (A; B is the next quarter), plus noise uniform in [0, 0.1] redrawn every 0.25 s. Background, persistent, intermittent (2 s every 10 s), changing (A 600 s, B 600 s, A 300 s), strong (amplitude 4), extended (4 h of random 4 s blocks: A, B, or none) |
| Sizes and seeds | 10, 100, 1000 synapses; 3 seeds. Extended run: 100 synapses, 1 seed |
| Start | Weights uniform in [0, 4/k] for k signal inputs (signal drive ≈ 2); 10×10 traits: [0, 0.08] (half field ≈ 2) |
| Metrics | Second half of each run; step h = 0.01 s; full resolution |
| Traits | v3 trait protocols on the 10×10 stimuli, with and without noise |
| Capacity | As in the [v3 capacity study](/archive/studies/v3-capacity): k-of-n patterns, 2 s on / 8 s gap, 3 exposures, frozen 2 s probes, AUC new > learned |
| Population | 200 cells reading the 10×10 input, feedforward. Each cell has random intrinsic rates (×/÷ 2; v3 also has random bias). Standard 1200 s protocol from `scripts/population.py` |
| Reproduce | `python scripts/compare_cells.py all`, `python scripts/compare_population.py`, `python scripts/compare_plots.py` (about 45 min on 10 workers) |
| Records | `results/competitive/{regimes,traits,capacity,sweep,timestep,population}.json`, `population.npz` |

## 1. Firing is chatter, not rhythm [#timing]

![Last 20 s of drive and firing under persistent signal](/_assets/competitive/traces.png)

| Persistent signal, 100 synapses | baseline | scratch | competitive |
|---|---|---|---|
| Firing share | 0.14 | 0.32 | 0.29 |
| Onsets per minute | 20 | 549 | 993 |
| Interval CV | 0.50 | 0.14 | 1.18 |
| Mean resource | 0.93 (`u`) | 0.05 | 0.43 |
| Mean \|1 − d\| | 0.040 | 0.028 | 0.005 |

- Without hysteresis, the delta rule holds the drive on the threshold. Activation toggles every
  few steps (a sliding mode).
- Onsets scale as `1/h`: 19,539 per minute at `h` 0.0005 and 124 at 0.125. The firing share
  stays at 0.286–0.290. The "episodes" are numerical, so burst and interval metrics carry no
  information for this model.
- The stationary relation holds: `ρ/γ (1 − 0.427)` = 0.287 against 0.287 measured.
- v3 reached the same result for its model B ([§14](/archive/models/v3/design-log#adopt)): a rhythm
  needs hysteresis or refractoriness.

## 2. No differentiation; the cell learns the noise [#differentiation]

![Mean signal and background weights over 4 h of mixed blocks](/_assets/competitive/weights.png)

| 100 synapses | baseline | scratch | competitive |
|---|---|---|---|
| Persistent: signal − background weight | −0.06 | +0.66 | −0.005 |
| Intermittent: firing during signal / without | 0.40 / 0.04 | 0.60 / 0.13 | 1.00 / 0.06 |
| Extended 4 h: firing during signal / without | 0.21 / 0.08 | 0.39 / 0.01 | 0.55 / 0.26 |
| Extended: background weight at 1 h / 4 h | 0.29 / 0.29 | 0.49 / 0.50 | 1.33 / 2.25 (rising) |
| Inhibitory synapses at end | 8–22% | 0% | 0% |

- **Normalization amplifies weak input.** In noise-only periods `‖x‖²` ≈ 0.33 (vs 25 with
  the signal), so `e xᵢ / (ε + R²‖x‖²)` is large on the noise inputs. The cell learns to fire
  on noise.
- **Competition cannot separate inputs.** `β|e|x̄` subtracts the same amount from every
  synapse, active or not, and vanishes when the drive sits at threshold (`|e|` ≈ 0).
- **Decay is inert.** It enters as `η λ` = 1e-5 /s, a time constant of about 28 h.
- The scratch cell differentiates on steady input (its update is not normalized), but only by
  draining its resource to 0.05 and growing compensatory weights.
- v3 also learns some noise: background 0.29 vs signal ≈ 0. It plateaus within 15 minutes.

## 3. Ablations [#ablations]

| Variant (100 synapses) | Changes vs the full model |
|---|---|
| No competition (β 0) | More background firing (intermittent 0.10 vs 0.06; up to +90% at 1000 synapses); background weights 2.63 vs 2.25 at 4 h |
| No decay (λ 0) | None measurable (2.39 vs 2.25 at 4 h) |
| Signed competition | Somewhat more background firing (intermittent 0.08 vs 0.06; up to +40%); background weights 2.52 vs 2.25 at 4 h |
| Resource-independent learning (R = 1) | The only one that matters: less noise learning (intermittent 0.02 vs 0.06), and signal weights keep growing with background weights (0.86 vs 0.32 at 4 h) |

No ablation changes a regime or the sign of differentiation. Competition only damps background
firing somewhat; decay has no measurable effect.

## 4. Operating regimes [#regimes]

![Regime across η and ρ under persistent and intermittent signal](/_assets/competitive/sweep.png)

| Regime | Where (100 synapses, 1200 s) |
|---|---|
| Stable | Persistent or changing signal at η ≤ 0.03, any β ≤ 2, ε, γ, ρ; λ ≤ 1e-3 |
| Drifting (noise learning) | Every background and intermittent run that fires; worse with faster η or slower ρ (signal − background −0.3 at defaults, −4.9 at η 1, ρ 0.0125) |
| Tonic | Recovery that outpaces depletion, ρ/γ ≥ 2 with slow learning (ρ 0.2, η 0.001: firing 100%) |
| Compensatory growth + inhibition | η 1, ρ 0.0125: R 0.06, signal weights 5.6, 75% of synapses inhibitory, drift 59 per hour |
| Inhibitory collapse, divergent | β 2 on background or intermittent input: every synapse negative, \|w\| 300–800 |
| Silent | λ 0.1; on background alone: η ≤ 0.003, β ≥ 1, or ε 1 |
| Numerics | Euler is stable up to `h` 0.125. Weights converge to first order (1e-4 at `h` 0.01). Windows of 0.1–10 s match per-step integration to ≤ 1e-4, because weights move slowly |

- The scratch cell diverges in 0.06 s under strong input at 1000 synapses. Its unnormalized
  Euler gain `η h ‖x‖²` ≈ 12 exceeds the stability limit of 2.
- No variant of the competitive cell diverged at the default β.

## 5. Traits [#traits]

Means of 3 seeds, no noise, 100 synapses. Firing share of stimulus time.

| Trait | baseline | scratch | competitive |
|---|---|---|---|
| Novelty, first 10 s of a new half field | 0.54 | 0.71 | 0.69 |
| Habituated, after 300 s | 0.32 | 0.32 | 0.25 |
| Rhythm: interval (CV) | 2.4 s (0.03) | 0.14 s (0.11) | chatter |
| Stimulus-specific novelty: new half after habituation | 0.55 | 0.22 | 0.25 |
| Familiar return / after 10 min rest | 0.41 / 0.42 | 0.30 / 0 | 0.25 / 0.67 |
| Flashes: first → late → after 2 min rest | 1 → 0.45 → 0.88 | 1 → 1 → 0.85 | 1 → 1 → 1 |
| Oddball: rare vs frequent | 0.89 vs 0.44 | 0.67 vs 0.89 | 0.97 vs 0.92 |
| Intensity 0.25 / 0.5 / 1 / 2 | 0.13 / 0.23 / 0.32 / 0.40 | 0 / 0.30 / 0.32 / 0.33 | 0 / 0.01 / 0.25 / 0.37 |
| Sparse moving dot, last minute | 0.52 | 0.06 | 0 |
| Learned inhibition (cue weight after A vs A+C) | 0.001 | 0.007 | 0.036 |
| With noise: spontaneous firing | 0.07 | 0.13 | 0 |
| With noise: firing to the cycle, last minute | 0.88 | 0.73 | 0.99 |

- **One cell resource means fatigue, not adaptation.** A new pattern after habituation fires
  no more than the familiar one, and oddballs draw no extra firing. v3 gets both from its
  per-synapse resources `u`.
- **Plasticity is too slow for habituation.** At η 0.01, 2 s flashes never habituate. Rest
  restores the novel response, so familiarity does not last.
- **The scratch cell forgets in silence.** With no input, its `competition · |e| · w` term
  decays weights at 0.0075 /s, so after 10 min the cell no longer fires at all.

## 6. Capacity [#capacity]

AUC that new patterns draw more firing than learned ones; responses are learned / new.

| Case | baseline | scratch | competitive |
|---|---|---|---|
| 100 synapses, K 20 | 0.96 (0.46 / 0.95) | 0.49 (silent) | 0.86 (0.99 / 1.00) |
| 100 synapses, K 100 | 0.74 | 0.50 | 0.74 (0.91 / 0.93) |
| 1000 synapses, K 100 | 0.99 (0.49 / 0.77) | 0.30 (inverted) | 0.98 (0.90 / 0.92) |
| K 20 then 1 h silence | 0.93 | 0.50 | 0.50 |
| K 20 then 50 other patterns | 0.90 | 0.50 | 0.86 |

The competitive cell's AUC rests on 1–2% response differences, partly from latency. Its
recall after silence comes from rested resources, not memory. The scratch cell is inverted at
1000 synapses: learned patterns fire more, a Hebbian sign.

## 7. Populations [#population]

![Firing of 200 random cells per model, with noise](/_assets/competitive/population.png)

| 200 random cells, with noise | baseline | scratch | competitive |
|---|---|---|---|
| Spontaneous (rest blocks): rate, synchrony χ | 0.07, 0.52–0.58 | 0.08–0.14, 0.71–0.77 | 0, then 0.13 after learning noise; 0.87 |
| Stimulus blocks: χ | 0.89–0.96 | 0.90–0.98 | 0.97–0.99 |
| Cell rates, 10th–90th percentile | 0.12–0.19 | 0.10–0.18 | 0.16–0.19 |
| Five-pattern decoding (leave-one-out) | 1.00 | 1.00 | 1.00 |
| Response dimensions (participation ratio) | 1.17 | 1.08 | 1.63 |
| Receptive-field similarity, end (start 0.00) | 0.80 | 0.86 | 0.71 |
| Without noise: decoding / cells silent to the noise pattern | 0.90 / 0% | 0.90 / 0% | 0.77 / 89% |
| Identical cells (no random parameters): decoding, χ | 0.73, ≈ 1 | 0.77, ≈ 1 | 0.57, ≈ 1 |

- **Every model collapses to one shared code.** Shared input plus a cell-wide error drives
  every cell toward the same receptive field (similarity 0.7–0.9). Responses are close to
  one-dimensional; patterns are decoded from small differences in rate.
- **Heterogeneity is the only source of diversity.** With identical cells, every model fires in
  lockstep (χ ≈ 1), and decoding drops by 0.2–0.4.
- **Only v3 is decorrelated at rest** (χ 0.5 with noise, 0.1 without), from its pacemakers
  and per-cell bias. The competitive population is silent at rest until it has learned the
  noise, and then fires to it in near-lockstep.
- Feedforward only; lateral connections are untested here.

## Design issues and next steps [#next]

| Issue | Cause | Options |
|---|---|---|
| Threshold chatter, no rhythm | No hysteresis; the error target equals the firing threshold | Hysteresis (one parameter, as in v3 and the scratch cell) or a refractory drain |
| Noise learning, slow drift | `÷ ‖x‖²` amplifies updates when input is weak | Normalize by a slow average of `‖x‖²`, or by `ε` comparable to the signal's `‖x‖²` |
| Competition does not differentiate | Uniform across synapses; scaled by `\|e\|`, which is ≈ 0 at threshold | Make it act on inactive synapses (`x̄ − xᵢ`), or gate it by firing (v3's heterosynaptic rule) |
| Restoration inert | Decay is multiplied by η: effective rate 1e-5 /s | Decay outside the `η` bracket |
| No stimulus-specific adaptation | One cell resource | Per-synapse resources (v3's `u`), at the cost of one state per synapse |
| No lasting familiarity | η too slow for 2 s exposures; the resource is the only adaptation | Faster η trades into noise learning (regime table); needs the normalization fix first |

Each option adds or moves a parameter; none has been tested. The scratch cell shares the chatter
(its hysteresis of 0.05 gives 0.14 s cycles), adds silent forgetting, and lacks the
normalization that makes the competitive cell numerically safe.

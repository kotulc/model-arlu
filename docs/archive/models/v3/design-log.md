---
title: Design Log
description: "How model v3 started: the late v2 sketches on inhibition, habituation, and rhythmic drive targets."
date: 2026-12-06
model: v3
---

# Design log: from v2 to v3

> **Archived.** The current model is described under [Models](/models).

Decisions and sketches, condensed. Use the [model v3 specification](/archive/models/v3) for the
current state.

## 1. Inhibition and saturation [#inhibition]

From `w₀ = 0.5` no weight ever turned negative. Homeostasis only constrains net drive, so
uniform small weights (0.02) satisfy it. Random signed starts already habituated and
responded to removed input (drive 14.5 vs 2.0 familiar), but the inhibition was inherited,
not learned. A channel pushing active weights apart learned a 50/50 split but saturated
every weight at ±1. Rejected: a sustainable cell should not maximize synaptic strength.

## 2. Habituation through synaptic depression [#depression]

| Variant | Novel input after habituation | Sustained input |
|---|---|---|
| Cell fatigue only | 50% firing | Fires at target |
| Per-synapse `uᵢ`, drain `∝ uᵢxᵢ` | 63% | Fires at target |
| Per-synapse `uᵢ`, fixed drain `cₐxᵢ` | 100% | Silent; weights run to 0.91 |
| Fixed drain, learning on effective input `xᵢuᵢ` | 100% | Silent; weights stable |

## 3. Rhythmic drive target [#target]

The rhythm becomes a moving target for the continuous drive, `D*(t) = 1 + sin − cos(πy*)`,
with tags `xᵢuᵢ(D* − d)`. With the update sized by the target error, flashes in the
expected phase keep firing, flashes at the trough stop, and an anti-phase input turned
inhibitory (−0.09) without saturation. The log-odds bias and the `R̄` target were no longer
needed.

## 4. Decision: continuous rework [#rework]

**User:** I think a fundamental re-think of the model around simple concepts is in order so
they may change: I want to work from a purely continuous baseline model for now and then
once those dynamics are settled and we see the appropriate traits and learning
characteristics we can derive a more computationally efficient windowed/batch update model.
I want to revisit all assumptions but still carry over most of the ideas we have been
working from: resource constrained fatigue for short term habitiation, rhythm based temporal
drive/state target, long term competitive consolidation, etc.

v2 was pinned at tag `model-v2`; v3 is developed on branch `model-v3`.

## 5. Continuous baseline: target depth and learning speed [#baseline]

First continuous runs (1200 s): habituation and timing worked, but no inhibition was learned
and the whole field learned about 100× slower than one input. The error budget
`|ē|/(1+|ē|) < 1` was shared among all active traces, so a drive error of ~48 was corrected
at under 1 unit per `τ`, split 100 ways. A bug was also fixed: consolidation now pauses with
salience, as the traces do; frozen traces had kept writing weights during habituation.

| Variant | − peak flashes silent by (w₀ 0.5 / random) | Anti-phase input wB | Habituation |
|---|---|---|---|
| `1 + sin`, error budget, `τ = 5` | never / 470 s | 0.01 | ✓ |
| `1 + 2 sin`, error budget, `τ = 5` | never / 410 s | −0.11 | ✓ |
| `1 + 2 sin`, error budget, `τ = 1` | 360 / 70 s | −0.12 | ✓ |
| `1 + 2 sin`, NLMS by `Σ(xu)²` | 220 s / 50 s | −0.12 | Lost: fatigue inflated updates |
| **`1 + 2 sin`, NLMS by `Σx²`, `τ = 5`** | **120 / 90 s** | **−0.12** | **✓** |

Adopted the last row; the `ē` trace and its budget were removed.

## 6. Stimulus cycle: shared trace gating [#gating]

From a random start, the cycle (flash, loom, bar, dot, noise) collapsed every weight to
−0.42 ± 0.01. Cause: one global salience `s` freezes all traces between presentations and
releases them together. The flash overshoots the target (drive about 20 vs 2), so every pixel
holds large negative credit; it keeps writing for the next four patterns, even on pixels they
do not use. The soft bounds then contract all weights toward one fixed point.

| Variant (1200 s) | Cycle, random start | Cycle, `w₀ = 0.5` | Anti-phase flashes | Other presets |
|---|---|---|---|---|
| Baseline: traces and updates gated by `s` | −0.42 [−0.44, −0.37] | 0.55 [0.53, 0.58] | Silent by 120 s | — |
| Hard bounds | −0.76, spread 0.02 | — | — | — |
| Traces leak at `1/τ` regardless of `s` | 0.05 [−0.64, 0.74] | — | Never silent | Dot learns slower |
| **Traces and updates gated by own `xᵢuᵢ`** | **0.04 [−0.66, 0.69]** | **0.04 [−0.12, 0.19]** | **Silent by 120 s** | **Unchanged** |

Frozen traces are needed: they carry credit across 2 s presentations. Per-synapse gating keeps
that memory but releases it only when that input returns. Adopted; `s` then gated only the
unused-input decay.

## 7. Decay gated by firing; salience removed [#decay]

With per-synapse gating, salience `s` only gated the unused-input decay. Removing the decay
(`λ = 0`) changed nothing where every lit pixel is on together, but sparse inputs saturated:
a 4-pixel dot cannot lift the drive to the target, so its error stays positive.

| Variant (1200 s) | Dot: crossed / other pixels | Dot, random start | Cycle, random start |
|---|---|---|---|
| Decay gated by `s` | 0.93 / 0.41 | 0.93 / −0.06 | [−0.66, 0.69] |
| No decay | **0.99 / 0.50** (other pixels never change) | 1.00 / initial values | [−0.81, 0.84] |
| **Decay gated by `y`** | **0.94 / 0.42** | **0.94 / −0.07** | **[−0.74, 0.78]** |

Adopted `y`: same pruning, no `max` over synapses, and firing now acts on learning. A cell that
never fires never prunes.

## 8. Target in [−1, 1]: offset as a parameter [#offset]

The target `1 + 2 sin` spanned [−1, 3]: centered on the threshold, with amplitude 2 to reach −1.
To keep it near [−1, 1], it became `b + sin` with offset `b` a parameter; activation fires at
`d ≥ 1` (no measurable change from `d > 1`).

| Offset `b` (1200 s, `w₀ = 0.5`) | In-phase flashes | Anti-phase w | Dot, firing | Noise, firing | Top+/bottom− w |
|---|---|---|---|---|---|
| `1 + 2 sin` (before) | 100% → 100% | −0.01 | 20 → 83% | 100 → 100% | 0.16 / −0.05 |
| 0 (pure `sin`) | 100 → 20% | −0.02 | 20 → 20% | 100 → 0% | 0.03 / −0.03 |
| 0.25 | 100 → 80% | −0.01 | 20 → 20% | 100 → 4% | 0.06 / −0.03 |
| **0.5** | **100 → 100%** | **−0.01** | **20 → 30%** | **100 → 31%** | **0.08 / −0.02** |
| 0.75 | 100 → 100% | 0.00 | 20 → 59% | 100 → 65% | 0.09 / −0.01 |
| 1 | 100 → 100% | 0.00 | 20 → 70% | 100 → 88% | 0.11 / 0.00 |

The top+/bottom− column comes from a random start.

With `b ≤ 0` the target never asks for firing, so the cell learns to stay sub-threshold and
fires only on novel input: a surprise detector. Raising `b` trades inhibition for learned
firing. Adopted `b = 0.5`. Habituation and novelty hold at every offset.

## 9. Homeostasis, partial depression, membrane rhythm [#homeostasis]

**Goal (user):** a learned pattern should reduce firing and let the cell settle into a
sustainable rate; rapid firing marks novelty, steady rhythmic firing is the equilibrium.

| Problem | Cause | Change |
|---|---|---|
| Learned-inhibited inputs (anti-phase) fall silent for good | Lowering the threshold cannot help: learning holds that drive (−0.5) below rest (0), so rest would fire first | `R` grows while fresh input meets silence and shifts the target, `D* + R − 1` |
| `R` and weights cycle (period ~800 s; noise 1–100%) | `R` integrates a firing error through a slow plant (learning) | Homeostasis rate `κ` (new parameter) below learning: `κ = ρ/2`, `τ = 5 → 3` |
| Sustained input falls silent | Fixed drain drives `uᵢ` to 0 | Depression drain `∝ uᵢ`: `uᵢ → 1/3` |
| Constant drive cannot fire rhythmically | The rhythm lived only in the target | Membrane rhythm `0.5 sin` added to the drive at activation |

| Variant (2400 s, `w₀ = 0.5`) | Anti-phase | Noise | Sustained | Top half returns / after pause |
|---|---|---|---|---|
| Shift, `τ 5`, `κ = ρ` | 0 ↔ 45%, cycling | 35–97%, cycling | Silent | 100% / 58% |
| Shift, `τ 2`, `κ = ρ/2` | ~22% | ~47% | Silent | 0% / 0% |
| Shift, `τ 3`, `κ = ρ/2` | ~24% | ~48% | Silent | 48% / 0% |
| + depression `∝ uᵢ` | 17–37% | 33–51% | 10–19%, bursts | — |
| **+ membrane rhythm** | **25–30%, every cycle** | **65–76%** | **15%, every cycle at the peak** | **~50% bursts, then rhythmic** |

Adopted the last row. Learned inhibition gives way to homeostasis: anti-phase weights end at
+0.02. `R` no longer scales the drive.

## 10. Simplification: activity-driven depression, emergent rate [#simplify]

**User:** short-term depression when the cell becomes over-active; long-term learning so that
familiar input keeps a steady firing rate; the cell matches excitation to a drive target, with
the bias adjusted when firing shifts toward an extreme. No explicit firing-rate set point.

| Variant (2400 s) | Novel burst | Familiar returns | Steady | Anti-phase | Cycling |
|---|---|---|---|---|---|
| §9 model (8 parameters) | 100% | ~50% | 13–15% | 30% after cycling | `R` ~800 s |
| M1: cell `R` drained by firing, back to 1 | 71% | 16–29% | 15% | 0% | None |
| M2: `Ṙ = ρs − cₐyR` | 65% | 48% | 49% | 20% | None |
| M3: M1 + synapses drained by `x·y` | 90–94% | 23–35% | 15% | 0% | None |
| **M4: M3 synapses + M2 `R`** | **100%** | **45%** | **35%** | **22–26%, steady** | **None** |

Adopted M4. `b` and `κ` are gone (6 parameters). `R` is the bias: `D* = R + sin θ`.

## 11. Sensitivity relaxes at rest [#rest]

`R` held its value at rest, so an over-active cell stayed less sensitive until input
returned. It now relaxes toward 1 as input fades: `Ṙ = ρ(s + (1 − s)(1 − R)) − cₐyR`, with no
stimulus-present rule and no new parameter.

| `R` at rest | `R` 120 s after over-activity | Anti-phase, late | Other presets |
|---|---|---|---|
| Holds | 0.93 | 26% | — |
| **Relaxes at `ρ`** | **1.00 (≈ 30 s)** | **0% (silent from ≈ 50 s)** | **Same; steady rate 35 → 37%** |
| Relaxes at `ρ/10`, `ρ/20` | 0.95–0.96 | 8–14% | Same |

Relaxing in the gaps between anti-phase flashes undoes the sensitivity built during them, so
inputs the rhythm opposes go silent again: learned inhibition returns. Adopted `ρ`.

## 12. No imposed rhythm [#emergent]

The membrane rhythm, not the target, timed firing, and the two together silenced the trough
twice over. Variants (2400 s, `w0 = 0.5`):

| Variant | Change | Trough flashes | Steady rate | Noise / cycle | Dot |
|---|---|---|---|---|---|
| Previous (§11) | `d = RΣwux`, membrane, `D* = R + sin θ` | 0% | 37% | 97% / 49% | 100%, `w` 0.85 |
| S1 | `D* = R` | 0% | 38% | 67% / 27% | 100%, 0.49 |
| S2 | `d = Σwux` | 0% | 36% | 97% / 49% | 100%, 0.78 |
| S1 + S2 | Both | 0% | 39% | 65% / 27% | 100%, 0.44 |
| S5 | Target rhythm only, no membrane | 0% | 32%, irregular chatter | 88% / 29% | 100%, 0.85 |
| **S6** | **No rhythm: `d = Σwux`, target `R`** | **39%** | **31%, regular** | **44% / 24%** | **19%, 0.51** |

Adopted S6. Under steady input, depression and recovery produce a regular rhythm of their own
(~0.3 s on, ~0.8 s off). The membrane amplitude, target amplitude, `f` and `φ` are gone
(4 parameters, 1 constant). Lost: any preference for input timing, and the sparse dot now
fires only about 20%.

An entrained oscillator (`θ̇ = 2πf − k y sin θ`, `D* = R + A cos θ`) was tried and rejected:
it imposes timing and adds `f` and `A`. Timing should instead differ between cells through
randomized intrinsic parameters: the period and duty cycle already follow `ρ` and `cₐ`.

## 13. Exploration: randomized cells, simplifications, a real rhythm [#explore]

Scratch runs at full resolution (every 0.01 s step), weights from 0.5. B stays the baseline;
B″ below is a proposal.

**B has a rate, not a rhythm.** Under steady input the drive sits at threshold and the cell
fires every 2–3 steps. The rate (31%) is the same at every `h`; the "episodes" are always one
step long. The ~1 s rhythm in §12 came from sampling every 0.1 s. At equilibrium `d = R = 1`
and `u = ρ/(ρ + cₐȳ)`, so the firing rate is `ȳ = (√5 − 1)/2 · ρ/cₐ`.

| Parameter (randomized ×/÷4, 40 cells) | Effect |
|---|---|
| `ρ`, `cₐ` | Set the steady rate through `ρ/cₐ` only; above about 1.6 the cell is tonic (no habituation) |
| `τ` | Learning speed; short `τ` (< 1.5 s) outruns depression and loses the novelty burst; long `τ` overshoots before settling |
| `λ` | No effect on any trait |

| Simplification | Effect | Verdict |
|---|---|---|
| `λ = 0` | Identical | Drop |
| No trace: `zᵢ = R − d` | Same traits; no learning overshoot | Drop `zᵢ` |
| `s` = mean of `xᵢuᵢ` over active inputs, not max | Identical | More local |
| Linear target `Ṙ = ρ(1 + s − R) − cₐyR` | Identical | Simpler |
| Hard bounds (clip only) | Same; no saturation | Simpler |
| Fixed `R = 1` | Rates inconsistent across protocols | Keep `R` |
| `s` = 1 whenever any input is on | Weaker habituation and novelty | Keep freshness |
| Ungated learning (`xᵢ`, not `xᵢuᵢ`) | Novelty burst 71% | Keep gate |

**Rhythm from hysteresis.** Fire when `d ≥ 1`; once firing, stop only when `d < 1 − β`.
Depression ends each episode and recovery starts the next: a relaxation rhythm, period
independent of `h`, perfectly regular. `β` sets the period and nothing else.

| `β` | On | Period | Rate |
|---|---|---|---|
| 0.02 | 0.3 s | 1.0 s | 31% |
| 0.05 | 0.8 s | 2.4 s | 32% |
| 0.1 | 1.6 s | 4.8 s | 33% |
| 0.3 | 6.2 s | 16 s | 37% |

**Biological grounding.**

| Mechanism | Evidence |
|---|---|
| Novelty from synaptic depression | Depression alone explains stimulus-specific adaptation, including its novelty part; true deviance detection also needs inhibition ([Mill 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3158038)) |
| Hysteresis | Plateau potentials from persistent inward currents: a neuron turns off at lower input than it turns on ([motoneuron model](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12644004/)) |
| Depression ends bursts | Depression as burst terminator in rhythm generators ([Nadim 1999](https://pmc.ncbi.nlm.nih.gov/articles/PMC22213)) |
| `R` grows when silent | Activity deprivation lowers spike threshold (intrinsic plasticity) ([Triesch 2004](https://proceedings.neurips.cc/paper_files/paper/2004/file/08f38e0434442128fab5ead6217ca759-Paper.pdf)) |
| `λ` | Heterosynaptic plasticity counters runaway weights ([Chistiakova 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4500102)); here the normalized rule already does |

**Proposal B″** (4 parameters `ρ`, `cₐ`, `τ`, `β`; per synapse `uᵢ`, `wᵢ` only):

```math
d=\sum_i w_iu_ix_i,\qquad y:\ 0\to1 \text{ at } d\ge1,\ \ 1\to0 \text{ at } d<1-\beta
```

```math
\dot u_i=\rho(1-u_i)-c_a\,y\,x_iu_i,\qquad \dot R=\rho\,(1+\bar s-R)-c_a\,y\,R,\qquad
\bar s=\operatorname{mean}_{x_i>0}\,x_iu_i
```

```math
\dot w_i=\frac{x_iu_i}{\tau}\,\frac{R-d}{\sum_j x_j^2},\qquad w_i\in[-1,1]
```

| Trait | B | B″ (`β` 0.05) |
|---|---|---|
| Novel burst; steady; familiar return | 100%; 31%; 39% | 100%; 32%; 41% |
| Familiar after 10 min rest vs novel | 39% vs 100% | 42% vs 100% |
| Rhythm under sustained input | None (flicker) | 0.8 s on, 2.4 s period |
| Oddball: standard / deviant (SSA index) | 37% / 58% (0.22) | 39% / 63% (0.24) |
| Flashes; noise; cycle; dot | 37%; 64%; 24%; 52% | 45%; 50%; 36%; 52% |
| Random cells, `ρ`, `cₐ`, `τ` (and `β`) ×/÷2, 40 each | No novelty in 10, silent noise in 4 (learning overshoot), no habituation in 1 | No failures; rates 16–60%, periods 1.3–4.5 s |

## 14. B″ adopted; B recorded [#adopt]

Adopted B″ (2026-12-07). The baseline it replaces, B (§12), is kept here for reference.

**B** (parameters `ρ` 0.05, `cₐ` 0.1, `τ` 3, `λ` 0.002; per synapse `uᵢ`, `zᵢ`, `wᵢ`):

```math
d=\sum_i m_iw_iu_ix_i,\qquad y=\mathbf 1\big[d\ge 1\big]
```

```math
\dot u_i=\rho(1-u_i)-c_a\,y\,m_ix_iu_i,\qquad
\dot R=\rho\,\big(s+(1-s)(1-R)\big)-c_a\,y\,R,\qquad s=\max_i m_ix_iu_i
```

```math
\tau\dot z_i=a_i\,(R-d-z_i),\qquad a_i=m_ix_iu_i
```

```math
\dot w_i=\frac{a_i}{\tau}\,\frac{z_i}{\sum_j m_jx_j^2}\,(1\mp w_i)
\;-\;\lambda\,y\,m_i[x_i=0]\,w_i|w_i|
```

**B″** is on the [model page](/archive/models/v3#baseline). Changes from B:

| Change | Why |
|---|---|
| Hysteresis `β` replaces `λ` | B has no rhythm: its drive sits at threshold and flickers every few steps. Hysteresis gives a regular, timestep-independent rhythm whose period `β` sets, matching plateau potentials. `λ` changed no measured trait |
| Traces `zᵢ` removed | Same traits; the trace's lag made learning overshoot (noise fell silent for minutes with long `τ`). One fewer state per synapse |
| Freshness: mean of active effective inputs, not max | Same traits; more local |
| Linear target `Ṙ = ρ(1 + s̄ − R) − cₐyR` | Same traits; simpler to read: `R` relaxes toward 1 plus freshness |
| Hard weight bounds (clip) | Same traits; learned weights stay within ±0.55, so the soft bounds never acted |

**Why B″ is preferred**

| Criterion | B | B″ |
|---|---|---|
| Rhythm | None (flicker at the timestep) | 0.8 s on every 2.4 s, regular, independent of `h` |
| State per synapse | `uᵢ`, `zᵢ`, `wᵢ` | `uᵢ`, `wᵢ` |
| Parameters | 4, one without measurable effect (`λ`) | 4, each with a distinct role: rate (`ρ/cₐ`), learning speed (`τ`), period (`β`) |
| Random cells, ×/÷2 (40) | No novelty in 10, silent noise in 4, no habituation in 1 | No failures; rates 16–60%, periods 1.3–4.5 s |
| Novel; steady; familiar return | 100%; 31%; 39% | 100%; 32%; 41% |
| Familiar after 10 min rest vs novel | 39% vs 100% | 42% vs 100% |
| Oddball: standard / deviant | 37% / 58% | 39% / 63% |

The reference solver now integrates `R`, `uᵢ`, `wᵢ` with RK45 between switching events,
holding the latch fixed in each run; the stepped model converges to it at first order
(5.9e-3, 3.2e-3, 1.3e-3 at `h` = 0.01, 0.005, 0.0025 on flashes then sustained input).

## 15. Open questions explored [#questions]

Scratch probes on B″ at defaults, weights from 0.5 unless noted.

**How the model behaves**

| Question | Finding |
|---|---|
| Why depression stops at `u = 1/3` | `u` drops in proportion to itself, so it never reaches 0: under constant firing it settles at `ρ/(ρ + cₐ) = 1/3`. In the rhythm it averages `ρ/(ρ + cₐȳ)`. The floor comes from the rates, the form keeps it above 0 |
| Why weights are learned "under depression" | Learning closes `R − d` with `d = Σ wᵢuᵢxᵢ` at the current `uᵢ`, so weights settle where depressed synapses meet the target. After rest `uᵢ` recovers, the same weights overshoot, and a familiar pattern bursts briefly |
| What ends the first burst | Learning, not depression: depression alone leaves a whole-field drive near 17. The burst lasts 5 s at `τ = 0.75`, 35 s at 3, 108 s at 6 |
| Two kinds of novelty | "Not seen recently": depression has recovered. "Never learned": unlearned weights sit above learned ones (about 0.03). With `w₀ ≤ 0.05` a never-seen pattern fires no more than a familiar one |
| Tonic boundary | Under constant firing `R* = ρ(1 + u)/(ρ + cₐ)`. The cell can stop only if `R* < 1 − β`, which holds for `ρ/cₐ` below about 1.5 (the golden ratio 1.618 as `β → 0`). Above it, cells fire tonically: a cell type, not a failure |
| `λ` | Unused inputs keep their starting weights, which is what keeps never-seen input novel. Pruning them would erase that novelty |

**Learned inhibition** (custom inputs: A and B are 25-pixel squares, the cue X is the bottom row)

| Protocol | Result |
|---|---|
| A alone vs A + bottom half, alternating | The added input goes to exactly 0: it is redundant, not inhibitory |
| Cue only during the first 1 s of each A | Slightly negative (−0.002 per pixel) |
| A, B, and A+B+X at random (X only in the compound, which overshoots) | X turns inhibitory: −0.12 to −0.26 per pixel, −0.5 to −1.2 total drive; firing to the compound falls from 77% (no cue) to 45%, near A or B alone (35%) |
| Summation: A vs A + X after training | 79–86% vs 3–12% (after the first probe): X suppresses A too |
| Extinction: X alone, 30 times | X turns excitatory (total +1.37). The learning rule behaves like Rescorla–Wagner: every pattern shown alone is learned toward `R`. Animals keep a conditioned inhibitor in this case |

Inhibition emerges where an input predicts excess drive, without any new mechanism.

**Separate synaptic rates** (`ρ_s`, `c_s` for `uᵢ`; `ρ`, `cₐ` for `R`)

| Setting | Steady | Period | Oddball contrast (SSA) |
|---|---|---|---|
| Coupled, defaults | 32% | 2.4 s | 0.24 |
| Coupled, both rates ×2 or ÷2 | 32%, 31% | 1.2 s, 4.7 s | 0.25, 0.26 |
| Cell ratio `ρ/cₐ` 1, 0.25, 0.1 | 53%, 19%, 9% | 2.1, 3.3, 6.4 s | 0.09, 0.41, 0.76 |
| Synapse `c_s` 0.05, 0.2 | 39%, 26% | 4.3, 1.4 s | 0.17, 0.37 |
| Synapse `ρ_s` 0.025, 0.1 | 26%, 38% | 2.7, 2.2 s | 0.38, 0.15 |
| Synapse `c_s` 0.4 | 84% | 0.6 s | 0.30 |

The cell's ratio sets the rate, the synapses' speed sets the period. Coupled, the rate is
still `ρ/cₐ` and the period is still the rates' common scale (and `β`). Decoupling adds only
an oddball contrast independent of rate, for 2 parameters. Not adopted.

**`β` fixed or random** (60 random cells, `ρ`, `cₐ`, `τ` ×/÷2)

| `β` | Period (10th–90th percentile) | Steady rate | Failures |
|---|---|---|---|
| Fixed 0.02 | 0.67–1.6 s | 17–64% | 1 tonic |
| Fixed 0.05 | 1.65–4.05 s (≈2.5×) | 17–65% | 1 tonic |
| Fixed 0.1 | 3.3–8.1 s | 19–69% | 2 tonic |
| Random ×/÷2 | 1.16–5.27 s (≈4.5×) | 17–60% | 2 tonic |

With `β` fixed, timing still differs through the rates' scale but loosely follows the rate
(r = 0.36). Random `β` doubles the spread and makes timing independent of rate. Kept as a
parameter for the wider spread.

## 16. Extinction, intensity, sparse connectivity [#probes]

**Extinction of inhibition.** Gating learning to protect a conditioned inhibitor fails:

| Gate | Result |
|---|---|
| Learn only while `d > 0` | During training, A's weights cross 0 as the large starting weights shrink; A then never learns again and stays silent. X ends excitatory |
| Learn only while firing | Same trap; also weaker learning overall (dot 33%, noise 36%) |
| Learn only with some excitatory drive (or only downward without it) | Same trap as `d > 0` |

Any gate of the form "learn only when excited" lets a suppressed pattern freeze, against the
"never silent" trait. Extinction by the cue alone is a structural property of the delta rule;
fixing it likely needs separate excitatory and inhibitory plasticity. Not pursued.

**Intensity** (whole field at amplitude `A`, weights from 0.5)

| `A` | Steady (sustained) | Rhythm on / period | Learned `w` | Periodic flashes | Probe after training at 1 |
|---|---|---|---|---|---|
| 0.1 | 8% | 2.0 / 23.5 s | 0.095 | 13% | 0% |
| 0.25 | 14% | 1.8 / 12.3 s | 0.041 | 20% | 22% |
| 0.5 | 22% | 1.3 / 5.8 s | 0.024 | 29% | 19% |
| 1 | 33% | 0.8 / 2.4 s | 0.016 | 45% | 41% |
| 2 | 40% | 0.4 / 1.1 s | 0.013 | 57% | 67% |
| 3, 4 | 44%, 46% after a burst of about 5, 15 min | — | 0.012, 0.011 | 92% (4) | 76% (4) |

Intensity is coded by rate and rhythm frequency; weights scale inversely, so learning
normalizes amplitude. Strong input habituates slowly: learning is paced by depressed synapses
(about `u²`), matching the classic finding that weaker stimuli habituate faster.

**Sparse connectivity** (connection density, 3 seeds)

| Density | Patterns ≥ 25 px | Dot (≤ 4 px) | Never-seen novelty | Oddball contrast |
|---|---|---|---|---|
| 1 | Baseline | 52% | 100% | 0.24 |
| 0.5 | Unchanged | 29–47%; weights up to 0.7–1.0 | 100% | 0.11–0.18 |
| 0.25 | Unchanged | 0–17%; weights near ±1 | 100% | 0.06–0.07 |
| 0.1, 0.05 | Unchanged except novelty | Silent | 30–92% | ≈ 0 |

Normalized learning keeps large patterns robust. Inputs that reach only a few connected
synapses push those weights to the ±1 limit and still can fall silent; never-seen novelty
fades because the starting drive (`w₀` times connected inputs) shrinks.

Decision: accept the sparse-input limit (a cell cannot respond to input it barely receives;
other cells in a population would), and scale starting weights to `w₀/density`, clipped to
[−1, 1]. With `w₀ = 0.5`: never-seen novelty 100% at density 0.5 and 0.25 (was 100%, 99–100%),
oddball contrast 0.23–0.25 at 0.5 (was 0.11–0.18) and 0.12–0.15 at 0.25 (was 0.06–0.07).
Below 0.25 the starting weights clip at 1 and novelty is only partly restored (49–100%).

### Extinction limits [#extinction]

| Finding | Animals | Rescorla–Wagner | B″ |
|---|---|---|---|
| A excites, A+X does not: X becomes an inhibitor | ✓ | ✓ | ✓ |
| X then shown alone, repeatedly | X stays inhibitory (Zimmer-Hart & Rescorla 1974) | X decays to 0 | X turns excitatory |
| Excitatory A extinguished, then time passes or context changes | Response returns (spontaneous recovery, renewal; Bouton) | No | No: the weight is erased |

| Missing | Effect |
|---|---|
| A "predicts nothing" outcome | The target `R ≈ 1` applies to every pattern shown alone, so any input left alone is learned toward firing |
| Separate excitatory and inhibitory weights | One net weight per input: unlearning and new inhibition are the same move, so extinction erases instead of overlaying |
| Context | Extinction in animals is context-bound; one cell has no context input |

Treated as population-level: inhibitory cells and context come with populations. The
single-cell model keeps the net weight.

## 17. Bias: background drive [#bias]

Drive `d = Σ wᵢuᵢxᵢ + b`, as in most ANNs. Scratch probes, weights from 0.5.

| Variant | Effect |
|---|---|
| Fixed `b` 0.25, 0.5, 0.75, 0.9 | Traits unchanged (novelty 100%, steady 31–33%, familiar 33–45%). Input weights shrink by `1 − b` (top half 0.032 → 0.003). The rhythm slows about `1/(1 − b)`: 2.4, 3.2, 4.8, 9.3, 15.6 s, since depression acts only on the input share of drive. Silent at rest |
| Fixed `b`, sparse dot at density 0.25 | Weights no longer saturate: largest 0.99 (no bias), 0.52 (`b` 0.5), 0.10 (`b` 0.9); firing 18% → 28–30% |
| Learned bias (always-on input, delta rule) | The bias learns the whole target: it climbs to +1 and holds drive at exactly the threshold at rest. Long-term familiarity is lost (familiar after 10 min rest 100%, same as novel) |
| Learned bias that also depresses | Same, partly: familiar after rest 69% |

In an ANN the bias absorbs the mean target so weights learn deviations. Here the target is
nearly the same for every pattern, so a learned bias absorbs the memory itself. A fixed bias
works like a resting potential closer to threshold: it lowers the input drive needed and
removes sparse-input saturation, at the cost of one parameter and a slower rhythm.

Adopted 2026-12-07 as a fifth parameter, `b = 0.25` by default, in [0, 1) (at `b ≥ 1` the
cell would fire at rest). At the default: novelty 100%, steady 33%, familiar 45%, oddball
70% vs 38%, rhythm 1 s on every 3.2 s. 60 random cells (all five ×/÷2): periods 1.9–8.3 s
(4.5×), rates 17–75%, 3 tonic cells, no other failures.

## 18. Assumptions revisited with the bias [#revisit]

Scratch variants of B″ at `b = 0.25`.

| Variant | Steady / familiar | Periodic flashes | Oddball contrast | Verdict |
|---|---|---|---|---|
| Current: `R` relaxes at `ρ` toward `1 + s̄` | 33% / 45% | 46% | 0.30 | Keep |
| `R` fixed at 1 | 100% / 87% | 94% | ≈ 0 | `R` is the rate controller: without its drain by firing the cell is tonic |
| `R` holds at rest (relaxes only while input is on) | 33% / 45% | 45% | 0.27 | Nearly identical; needs an extra condition, so no gain |
| `R` relaxes at `cₐ` | 52% / 65% | 76% | 0.08 | The rate follows the target's own rate ratio; weaker contrast |
| `R` rests at `b` (toward `b + s̄`) | 8% / 13% | 0% | — | Familiar input goes silent |
| Threshold 0.8 | 47% / 59% | 100% | 0.08 | Flashes no longer habituate |
| Threshold 1.2, 1.5 | 22%, 12% / 28%, 16% | 3%, 0% | 0.53, 1 | Familiar input goes silent |

The threshold is not a free choice: learning holds familiar drive at `R`, whose resting level
is 1, so the cell keeps firing only if the threshold sits at that level. A threshold above 1
is the same as a target resting below threshold, which silences familiar input.

**Extinction with the bias** (compound protocol, 5-pixel cue)

| `b` | Inhibitor X (total drive) | A vs A + X | X after 30 presentations alone |
|---|---|---|---|
| 0 | −0.99 | 79–86% vs 3–12% | +1.37 |
| 0.25 | −0.73 | 79–86% vs 11–20% | +1.03 |
| 0.5 | −0.48 | 78–87% vs 21–29% | +0.67 |
| 0.75 | −0.21 | 73–84% vs 35–44% | +0.34 |

Inputs supply only `1 − b` of the drive, so every learned weight scales by `1 − b`: the
inhibitor and its excitatory reversal both shrink, and inhibition suppresses less. The
limit is unchanged: a pattern shown alone is still learned toward `R`, now supplying `R − b`.

## 19. Dynamic threshold: spontaneous firing at rest [#pacemaker]

Idea: the threshold `θ` falls while the cell is silent, eventually below the bias `b`, so a
resting cell fires periodically; firing raises it again. Scratch iterations against B″
(`b = 0.25`):

| Iteration | Rule | Result |
|---|---|---|
| 1 | `θ̇ = −ρ(1 − y)θ + cₐy(1 − θ)` | At rest: 16% firing every 4.4 s. Habituation lost: `θ` sinks in every gap, so periodic flashes and noise fire 100% |
| 1b | Learning target `θ` instead of `R` | Fires non-stop: the cell aims its drive at its own threshold |
| 2 | Fall slower (`kd` 0.005) or rise faster (`ku` 1–5); fall only without input | `ku` 5 with fall-only-at-rest matches B″ (steady 33%, flashes 47%) with brief events at rest every 5.1 s; `kd` sets the resting period (20–40 s). Two new parameters |
| 3a | `θ` replaces hysteresis (`β` ≈ 0) | The rhythm collapses to flicker (0.02 s episodes) |
| 3b | `θ` replaces `R` (target fixed at 1) | Over-habituates: familiar input 1–7%, flashes 3–31% |
| 4 | Fall at `ρ` only without input; any firing resets `θ` to 1 | No new parameters. Single-step events at rest every `ln(1/b)/ρ` (27.7 s at `b` 0.25, 13.9 s at 0.5); stimulus traits as B″ (steady 33%, familiar 45%, flashes 46%, oddball contrast 0.25 vs 0.30) |
| 4b | As 4, but `θ` also falls during silent phases with input | Faster rhythm (1.05 s), traits similar |

Iteration 4 adds one state and two rules but no parameter. Its events are one timestep long,
so they leave the cell's state unchanged: spontaneous output with no effect on the single
cell, but relevant once other cells receive it.

Kept on file for the population phase: the aim is a pacemaker signal from a subset of cells
to coordinate others. Iteration 4 replaces the fixed threshold 1 with `θ`; every other
equation of B″ is unchanged:

```math
y:\ 0\to1\ \text{when}\ d\ge\theta,\qquad 1\to0\ \text{when}\ d<\theta-\beta
```

```math
\dot\theta=-\rho\,\theta\quad\text{while } y=0 \text{ and no input is on},\qquad
\theta\leftarrow1\ \text{when } y=1
```

At rest `d = b` and `θ = e^{−ρt}`, so the cell fires once every `ln(1/b)/ρ`.

## 20. Ground-up rethink and an adaptive pacemaker [#rethink]

A scratch model with switchable parts (defaults reproduce B″ exactly), asked two questions:
how much of B″ is needed, and can the cell predict and align with periodic input?

**Ablations** (`b = 0.25`)

| Removed or replaced | Result | Verdict |
|---|---|---|
| Synaptic depression `uᵢ` | Familiar = steady (51%); oddball contrast 0.13; slow 9.6 s rhythm | Needed: stimulus-specific habituation |
| Hysteresis `β` | Flicker instead of a rhythm | Needed |
| Bias `b` | No change in this suite | Optional: sparse input, timing spread |
| Learning | Fires 100% everywhere | Needed |
| Freshness `s̄` (any input counts as fresh) | Familiar ≈ steady (55/53%) | Needed: novelty contrast |
| Normalization `Σx²` | Noise and dot fire 100% | Needed |
| `R` replaced by an instantaneous target (`s̄(1 + s̄)`, `k·s̄`) | Sustained input fine; periodic flashes 100% | `R`'s slow memory of firing across gaps is needed |

B″ is close to minimal: every part above but the bias carries a trait.

**Prediction.** New tests: periodic flashes (10 s or 5 s), then omitted. B″ and the fixed
pacemaker (§19) never fire at omitted onsets. An adaptive timer does:

| Rule | Form |
|---|---|
| Timer | `θ` resets to 1 at each stimulus onset and at a spontaneous event; otherwise `θ̇ = −κθ` |
| Threshold | 1 while any input is on; `θ` otherwise (so the timer acts only between stimuli) |
| Learning `κ` | At each onset: `ln κ += (1/τ)(predicted − actual interval)/actual interval`, where the predicted interval is when the timer reached (or would reach) `b`; starts at `κ = ρ` |

| Test | Result |
|---|---|
| Stimulus traits | Identical to B″ (oddball contrast 0.24 vs 0.30) |
| Omitted onsets after training, 10 s / 5 s period | Fires at 6/6 and 12/12, never off-phase; drift 0.01 s per cycle |
| Period switch 10 → 6 s | Intervals 6.2 s after 40 s, 6.01 s after 100 s |
| Onsets jittered ±1 s | Learns the mean (9.6 s) |
| At rest before any stimulus | Pacemaker every `ln(1/b)/ρ` |
| A 0.5 s lead for anticipation | 100% anticipation, but omission timing breaks |

No new parameters (rate `1/τ`, start `ρ`); new state `θ`, `κ`. The rule is event-based
(onsets) and one timer serves the whole cell, not each pattern.

**Round 2** (strength, forgetting, anticipation):

| Variant | Two streams (P10 strong, P7 weak) | P10 fades to 0.2, P7 stays | Rhythm stops | Weak probes on time / mid-period | Cue, predictive / random |
|---|---|---|---|---|---|
| Timer | 6.2 s (neither) | 5.2 s | Stays 6.0 s | 0/6 / 0/6 | 40 / 26 of 40 |
| Strength-weighted updates | 6.5 s | 7.0 s ✓ | Stays | 0/6 / 0/6 | 40 / 36 |
| Forgetting toward `ρ` | Drifts | Drifts | 6 → 17 s ✓; omission 6/6 → 2/6 | — | — |
| Readiness (onset threshold = timer) | 6.2 s | 5.2 s | Stays | 6/6 / 6/6 (no timing preference) | 40 / 39 |

- One cell-wide onset signal merges concurrent rhythms; separating them needs per-input timing.
- Forgetting fast enough to recover trades against holding through omissions.
- No anticipation: cue firing is novelty, and a backward shift would need a temporal-difference
  signal.

**Decision (2026-12-07):** prediction dropped as a cell-level goal; timing should emerge, not be
learned toward a target. The adaptive timer is not adopted. Evidence for single-cell interval
learning is narrow (cerebellar Purkinje cells); anticipation is mostly a population effect.

## 21. Bias as a depressing synapse [#vbias]

Question: which simple excitability dynamics make temporal alignment emerge, and how does it
affect responses and learning as periodic input comes and goes? Scratch family over B″:

| Mechanism | New state | Pacemaker | Entrainment | Traits |
|---|---|---|---|---|
| `pace`: threshold falls while silent with no input (§19) | `θ` | All cells, `ln(1/b)/ρ` (13–52 s) | Reset only | As B″ |
| `fat`: threshold falls whenever silent | `θ` | All cells | Reset only | Sustained rhythm 3× faster; weak probes always fire |
| **`vbias`: bias `b·v`, `v` depressed like a synapse** | `v` | `b > 1` | Mode locking | As B″ up to `b` ≈ 1.1 |
| `rbias`: bias `b·R` | None | `b > 1` | Mode locking | `b > 1` cells pause during input and fire at its offset |

Learning uses the full drive (with the effective bias) in every variant.

**`vbias` across `b`** (defaults otherwise): pacemaker period 25.7 s (`b` 1.02), 14.5 (1.05),
8.7 (1.1), 5.1 (1.2), 2.6 (1.5); larger `β` or smaller `ρ` lengthen it.

| `b` | Cell type | Repeated flashes | New input | Rest rebound |
|---|---|---|---|---|
| < 1 | Responder (as B″) | 45% | 100% | 50% |
| 1.05–1.1 | Responsive pacemaker | 45% | 100% | 31–44% |
| ≥ 1.2 | Novelty-detecting pacemaker | 0–12% | 100% | 0% (oddball contrast up to 0.76) |

**Entrainment** (`b` 1.1, own period 8.7 s, 0.5 s flashes): 1:1 at 9 s (lock 0.90), 1:2 at 3 s,
extra spontaneous events at 15–30 s. After input stops the own period returns within a cycle:
there is no memory of the rhythm.

**Randomized populations** (48 paired cells; rates ×/÷2; pass rates %):

| | B″ | B″, wide `b` | `pace` | `vbias` | `vbias`, wide `b` | `rbias`, wide `b` |
|---|---|---|---|---|---|---|
| Novelty then habituation | 83 | 83 | 83 | 83 | 83 | 83 |
| Fires to input | 100 | 71 (tonic) | 100 | 100 | 88 | 81 |
| Periodic habituation | 77 | 83 | 77 | 77 | 81 | 83 |
| Long-term familiarity | 90 | 98 | 90 | 94 | 98 | 94 |
| Deviance | 79 | 81 | 79 | 75 | 79 | 79 |
| Pacemakers | 0 | 0 | 48 | 0 | 14 | 14 |
| Synchrony at rest / after rhythm / aperiodic input (χ) | — / — / 0.78 | — | 0.14 / 0.14 / 0.77 | — / — / 0.80 | 0.14 / 0.14 / 0.54 | 0.14 / 0.15 / 0.52 |

`b` 0.25 ×/÷2, or wide: 0.5 ×/÷3. Failures shared by all models come from `ρ ≈ cₐ` (the tonic
boundary), not the bias.

- Pacemakers stay desynchronized: entrainment ends with the input, so cells do not converge
  on one rhythm.
- Pacemakers spread responses to aperiodic input (synchrony 0.8 → 0.54).
- Phase matters: weak probes fire 64/73/47/19% across the quarters of a pacemaker's cycle.
- Learning of aperiodic patterns is unchanged by a periodic background.
- A pacemaker's spontaneous firing drains `R` between inputs, lowering its rest rebound.

**Decision (2026-12-07):** adopted. The bias is an always-on input with fixed weight `b`; its
resource follows the synaptic rule:

```math
d=\sum_i m_iw_iu_ix_i+b\,v,\qquad \dot v=\rho(1-v)-c_a\,y\,v
```

- No new parameters; one state per cell; the rule `b < 1` is dropped (`b ≥ 0`).
- Random cells draw `b` log-uniform in [1/6, 1.2]: about one in eleven is a pacemaker; the cap
  keeps most pacemakers responsive.
- Cost below `b` = 1: sustained rhythm 2.4 s instead of 3.2 s; familiar return 38% vs 41–45%.
- Numerics: pacemaker switching is first-order but magnified (each cycle's slow approach to
  threshold turns a step's error in `v` into about 0.05 s of timing at `h` 0.01); the reference
  solver locates switches exactly.
- Replaces the §19 threshold pacemaker: pacemakers now come from the randomized `b`.

## 22. Capacity variants: forgetting, target, bounds [#forgetting]

The [capacity study](/archive/studies/v3-capacity) found a proactive limit (new patterns come to look
familiar) and slow first learning. Variants, each on the capacity tests (Python) and the trait
suite (browser):

| Variant | Capacity, 100 / 1000 synapses (10% / 50% patterns) | After 1 h silence | B after A (alone 0.88) | Trait cost |
|---|---|---|---|---|
| Baseline | 78 / 33, 364 / 101 | 0.89 | 0.49 | — |
| Forgetting toward the starting weight, always, `λ` 3e-5 | 82 / 34, >500 / 116 | 0.70 | 0.64 | Rest rebound 50 → 71% |
| Same, `λ` 1e-4 | 78 / 26, >500 / 260 | 0.50 | 0.90 | Rest rebound 100%; familiar after rest 68% |
| Heterosynaptic (only unused synapses, only while input is on), `λ` 1e-4 | 81 / 34, 459 / 111 | 0.91 | 0.58 | Familiar return 38 → 51%; SSA 0.26 → 0.39 |
| Same, `λ` 3e-4 | 86 / 36, >500 / 139 | 0.93 | 0.76 | Familiar return 77%; SSA 0.47 |
| Same, `λ` 1e-3 | 102 / 41, >500 / >500 | 0.96 | 0.95 | Familiar return 100%; noise never habituates |
| Lower resting target, `R → 1 + g·s̄`, `g` 0.5 / 0.25 | No change | 0.89 | 0.51 | Steady 20 / 12%; slower rhythm; SSA 0.49 / 0.67 |
| No weight clip, no `R` clamp | No change | 0.89 | 0.51 | None; one weak input (0.3) learns a weight of 2.5 and fires 21% |
| Soft bounds (`ẇ` scaled by `1 ∓ w`) | No change | 0.89 | 0.50 | None |

- Time-based forgetting trades memory for capacity: at rates that help, memory is gone in an
  hour.
- Heterosynaptic forgetting keeps memory through silence and frees weights only under new
  learning; its cost is familiarity between alternating patterns.
- A lower target does not speed first learning (one pattern, 3 exposures, stays unlearned):
  the limit is `τ` against 6 s of exposure. It only sets the firing rate.
- The weight bounds almost never bind: the normalized delta rule stops at the target.

**Decision (2026-12-07):** adopted heterosynaptic forgetting with `λ` = 1e-4 as a sixth
parameter, and removed the weight clip and the `R` clamp (bounds checks stay):

```math
\dot w_i=\frac{a_i}{\tau}\,\frac{R-d}{\sum_j m_jx_j^2}+\lambda\,m_i\,[x_i=0]\,\Big[\sum_j m_jx_j>0\Big]\,(w_i^0-w_i)
```

Resting weights `w⁰ᵢ` are the starting weights. Measured with the adopted model: familiar
return 51% (was 38%), oddball 82% vs 36%, learned inhibition −0.72; every other trait within
a few percent.

## 23. Target dynamics, consolidation, firing-gated forgetting [#consolidation]

After the [biological comparison](/archive/models/v3/biology), variants aimed at its desirable
properties: fast first learning, overtraining that strengthens memory, dishabituation, and
timing-dependent learning. Scored on capacity (2 s probes, 3 exposures, 10 min silence),
retention of 20 patterns after 300 interfering ones, the trait suite, and habituation protocols
at 10/100/1000 synapses. Scratch harness, not in the repo.

### Target dynamics [#target]

| Variant | Effect |
|---|---|
| Separate rates for `R` (drain `c_R`, recovery `ρ_R`) | Only the ratio `q = c_R/ρ_R` matters: steady firing share `1/(1 + q)` (q 2, 4, 8, 16 → 32, 19, 11, 6%) |
| Sparser set point (`q` 4–8) | First learning faster (silent after 3–10 exposures), SSA 0.39 → 0.6–0.8; steady firing 11–19%, retention 0.85 → 0.65 |
| `q` ≤ 1 | Tonic: capacity at chance |
| `R` fixed at 1, or no freshness term | Rhythm and habituation lost, or sustained input silenced |
| Learning rate × `R`, × freshness, or only while silent | No change, or no learning |
| Faster `τ` (1, 0.3 s) | First learning in 1–3 exposures, but a new pattern is learned within its own first presentation: novel 100 → 68 / 47%, SSA 0.12 / 0.07, capacity halves |

`R` is a homeostatic duty-cycle set point, tied here to the synapses' `cₐ/ρ`. It sets activity,
not capacity.

### Timing dependence [#stdp]

Pairing a 0.2 s input with a forced 1 s firing episode (with depolarization), 20 pairings:

| Timing | Weight change |
|---|---|
| Input alone | +0.34 |
| Input overlaps firing | −0.42 |
| Input 1–10 s after firing | +0.27 to +0.30: the drained target recovers over about `1/ρ` |
| Input before firing, no overlap | +0.32, as alone |

Anti-Hebbian, with a one-sided post-before-pre window, as in cerebellum-like structures that
cancel predictable input.

### Consolidation and forgetting gates [#gates]

| Variant | Recall after interference (3 / 10 / 30 exposures) | Capacity AUC, K 100 / 200 at 100 synapses | Capacity at 1000 synapses |
|---|---|---|---|
| Baseline (`λ` 1e-4, gate: any input on) | 0.83 / 0.85 / 0.85 | 0.78 / 0.61 | 200 |
| `λ` 1e-3, no consolidation | 0.52 / 0.46 / 0.50 | 0.82 / 0.68 | — |
| `λ` 1e-3, `κ` 1e-4 | 0.83 / 0.89 / 0.95 | 0.82 / 0.67 | 500 |
| Gate on firing to input, `λ` 1e-2, `κ` 1e-3 | 0.92 / 0.93 / 0.93 | 0.83 / 0.66 | 500 |
| Gate on firing to input, `λ` 3e-3, `κ` 1e-4 | 0.77 / 0.86 / 0.96 | 0.83 / 0.68 | 1000 |
| Time-based forgetting, `λ` 1e-3 | 3-exposure memories gone after 10 min silence, with or without `κ` | — | — |

- Consolidation (`w⁰` tracks `w` at `κ`) makes forgetting safe: forgetting returns a synapse to
  its practiced value. `λ/κ` near 10 works; at 100 memories are lost before they consolidate.
- Overtraining now strengthens memory (below-zero analog).
- Gating on firing alone erases a pacemaker's memory during its spontaneous firing (0.89 →
  0.50 in 1 h); gating on firing to input keeps it (0.98 → 0.91).
- Sparse patterns (5% on) lose a little (K 50: 0.86 → 0.81); dense ones gain.

### Dishabituation [#dishabituation]

A novel flash lowers the next responses to a habituated pattern (60 → 52%) at every starting
scale near threshold. Restoring `R` after the flash removes the effect; restoring `v` does not.
The novel firing drains the target, so the next presentations learn down: a cell-level firing
budget. Only from starting weights far above threshold does firing-gated forgetting restore the
response (67 → 81%).

**Decision (2026-12-08):** adopted firing-gated forgetting (`λ` 3e-3) and consolidation (`κ`
1e-4) as a seventh parameter:

```math
\dot w_i=\frac{a_i}{\tau}\,\frac{R-d}{\sum_j m_jx_j^2}+\lambda\,y\,m_i\,[x_i=0]\,\Big[\sum_j m_jx_j>0\Big]\,(w_i^0-w_i),\qquad
\dot w_i^0=\kappa\,m_i\,(w_i-w_i^0)
```

Preset changes: from the presets' strong starting weights (25× threshold per half-field), a
pattern unseen for minutes while another drives firing is forgotten (habituation preset top
return 47 → 100%; pacemakers' final top 0–37 → 73%), and noise habituates less (55 → 81%).
Other presets unchanged.

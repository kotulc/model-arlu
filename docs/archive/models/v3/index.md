---
title: Model v3
folder_title: v3 · Continuous rework
description: "Draft for feedback. A continuous single-neuron model: activity-driven synaptic depression, firing hysteresis that yields an emergent rhythm, a depressing background bias that makes some cells pacemakers, a self-regulating target drive, unbounded learning toward it, heterosynaptic forgetting, and slow consolidation."
status: experimental
model: v3
---

# Model v3: continuous rework

> **Archived.** The current model is described under [Models](/models).

**Draft for feedback.** v3 models one neuron as a small set of continuous equations. The goal
is a cell that regulates itself: it bursts on new input, settles into steady rhythmic firing on
familiar input, and learns which inputs to trust, all from local signals and with no target
firing rate or rhythm written in. A cheaper windowed model is to be derived once these
dynamics settle.

| Record | Value |
|---|---|
| Status | Draft, design in progress; feedback wanted on the [desired traits](#traits) and [open questions](#open) |
| Model | B″ with a depressing bias (adopted 2026-12-07); the previous baseline B is recorded in the [design log](/archive/models/v3/design-log#adopt), the bias change in [§21](/archive/models/v3/design-log#vbias), forgetting and unbounded weights in [§22](/archive/models/v3/design-log#forgetting), firing-gated forgetting and consolidation in [§23](/archive/models/v3/design-log#consolidation) |
| Code | Branch `model-v3`: `arlu/model.py`, `arlu/simulate.py`, [dashboard](/archive/dashboards/v3-cell) (`site/components/`) |
| Size | 7 parameters, 1 constant (threshold); state: `R`, bias resource `v`, and firing latch `y` per cell; `uᵢ`, `wᵢ`, and resting (consolidated) weight `w⁰ᵢ` per synapse |
| Replaces | [v2](/archive/models/v2), pinned at tag `model-v2` |
| Rationale | [Approach](/archive/models/v3/approach), [Design log](/archive/models/v3/design-log) |

## Desired traits and behaviors [#traits]

What the cell should do, and how the current model measures up (600–1200 s runs at full
resolution, see [Observed behavior](#observed)).

| Trait | Desired behavior | Status |
|---|---|---|
| Novelty response | A new pattern makes the cell fire rapidly (a burst) | ✓ 100% of the first 10 s |
| Habituation | Unchanging or familiar input settles into steady firing, not silence | ✓ about 32% |
| Familiarity | A pattern seen before bursts less on return, even after a long rest | ✓ 42% after 10 min rest vs 100% when new; ✗ from strong starting weights, 5 min of another pattern restores the burst ([§23](/archive/models/v3/design-log#consolidation)) |
| Rhythmic steady state | At equilibrium the cell fires regularly | ✓ 0.8 s on every 2.4 s; regular to the timestep |
| Differentiation | Cells with random intrinsic parameters differ in rate and timing but keep the traits | ✓ 60 random cells (rates and `λ` ×/÷2, `b` in [1/6, 1.2]): rates 10–91%, periods 0.9–12 s; 1 tonic cell, 5 pacemakers |
| Spontaneous rhythm | Some cells fire on their own at rest, each at its own period | ✓ cells with `b > 1` are pacemakers: every 26 s (`b` 1.02) to 5 s (`b` 1.2); others stay silent |
| Entrainment | Periodic input pulls a pacemaker's firing into step while it lasts | ✓ 1:1 locking near the cell's own period, 1:2 for faster input; the own period returns within a cycle, so cells keep distinct rhythms |
| Short-term depression | Over-activity weakens the inputs that caused it, within seconds | ✓ synapses depress only while their input is on and the cell fires |
| Emergent firing rate | The rate results from input and the cell's history; no set point is written in | ✓ no target rate or imposed rhythm |
| Recovery at rest | After a pause the cell returns to its resting state | ✓ flashes fire 88% again after 2 min |
| Long-term learning | Weights learn which inputs drive the cell | ✓ normalized delta rule toward the target drive |
| Memory capacity | Many patterns stay familiar; memories last through silence | ✓ AUC ≥ 0.75 up to about 100 sparse patterns at 100 synapses, 1000 at 1000; unchanged after 1 h ([§23](/archive/models/v3/design-log#consolidation); [study](/archive/studies/v3-capacity) predates it) |
| Forgetting | Unused memories give way to new learning, not to time | ✓ unused synapses relax back only while the cell fires to other input; silence and a pacemaker's own firing preserve memory |
| Consolidation | Practice makes memories durable | ✓ recall after 300 interfering patterns 0.77 / 0.86 / 0.96 for 3 / 10 / 30 exposures |
| Deviance response | A rare pattern among frequent ones draws more firing | ✓ 82% vs 36% (oddball, 10% rare) |
| Never fully silent | Every stimulus keeps some firing | ✓ all presets fire 32–81% at the end; strong pacemakers (`b` near 1.2) are the exception: they ignore repeated input and fire only to new input |
| Intensity coding | Stronger input fires faster; weak input habituates faster | ✓ amplitude 0.1–2: 7–41%, period 19–1.2 s |
| Sparse input | A few strong pixels can drive the cell as well as a full field | ✓ the dot fires 52%; a single weak input can learn a weight above 1 and fire |
| Learned inhibition | Inputs that predict too much drive can turn inhibitory | ✓ a cue shown only with an overshooting compound turns inhibitory (−0.72); extinction differs from animals |
| Graded synapses | Weights stay graded without bounds | ✓ no clipping; learned weights stay within ±0.41 across random cells |
| Competition | Active inputs share one correction | ✓ |
| Locality | Each synapse uses only its own input and resource plus cell-level signals: drive, target, firing | ✓ (`R` reads the mean freshness of active inputs) |
| Prediction | Fire at the expected time of an omitted periodic stimulus | Not pursued: a learned timer works for one clean rhythm only ([§20](/archive/models/v3/design-log#rethink)) |
| Few parameters | Fewer, intrinsic parameters; everything else derived or regulated | 7 parameters, 1 constant |

## How it works [#mechanisms]

| Mechanism | In words |
|---|---|
| Drive | Each input `xᵢ` is weighted by `wᵢ` and by its synapse's resource `uᵢ`; a background bias `b` is added, scaled by its own resource `v` |
| Bias | An always-on input of fixed weight `b`, depressed by firing and recovering at rest like any synapse. Below 1 it lowers the drive inputs must supply; above 1 the cell fires on its own, a pacemaker |
| Firing with hysteresis | The cell starts firing when the drive reaches 1 and stops only when it falls below `1 − β`, like a plateau potential |
| Short-term depression | While the cell fires, every synapse whose input is on loses resource; it recovers at rest. A familiar pattern's synapses are depressed, a new pattern's are fresh, so the new one bursts |
| Emergent rhythm | Depression ends each firing episode, recovery starts the next. `β`, `b`, and `ρ` set the period, `ρ/cₐ` mostly sets the share of time firing |
| Pacemaker | With `b > 1`, firing drains `v` until `bv < 1 − β`; recovery brings `bv` back to 1. The period follows from `b`, `β`, and `ρ`; input that makes the cell fire also drains `v`, which resets the cycle and so entrains it |
| Target drive | `R` relaxes toward 1 plus the freshness of the input and is drained by firing. It is the drive the cell aims for |
| Learning | Each active synapse moves its weight to close the gap between target and drive, in proportion to its effective input; the correction is shared across active inputs. Weights have no bounds: the rule stops at the target |
| Forgetting | While the cell fires to input, connected synapses whose input is off relax toward their resting weights at `λ`. Silence preserves memory; new learning frees unused weights (heterosynaptic plasticity, driven by postsynaptic activity) |
| Consolidation | Resting weights start as the starting weights and track the weights at `κ`. Forgetting returns a synapse to its consolidated value, so practiced memories survive interference |

## Equations [#baseline]

```math
d=\sum_i m_iw_iu_ix_i+b\,v,\qquad
y:\ 0\to1\ \text{when}\ d\ge1,\qquad 1\to0\ \text{when}\ d<1-\beta
```

```math
\dot u_i=\rho(1-u_i)-c_a\,y\,m_ix_iu_i,\qquad
\dot v=\rho(1-v)-c_a\,y\,v,\qquad
\dot R=\rho\,(1+\bar s-R)-c_a\,y\,R,\qquad \bar s=\operatorname*{mean}_{m_ix_i>0}\,a_i
```

```math
\dot w_i=\frac{a_i}{\tau}\,\frac{R-d}{\sum_j m_jx_j^2}+\lambda\,y\,m_i\,[x_i=0]\,\Big[\sum_j m_jx_j>0\Big]\,(w_i^0-w_i),\qquad a_i=m_ix_iu_i
```

```math
\dot w_i^0=\kappa\,m_i\,(w_i-w_i^0)
```

| Symbol | Meaning |
|---|---|
| `xᵢ`, `mᵢ` | Input to synapse `i` (one pixel of a 10×10 stimulus); connection mask |
| `d`, `y` | Drive, including the bias `bv`; activation (0 or 1), a latch with hysteresis `β` |
| `uᵢ` | Synaptic resource in [0, 1]; drained at `cₐ` while the cell fires and input `i` is on, recovers at `ρ` |
| `v` | Bias resource in [0, 1]: the same rule as `uᵢ` for an input that is always on |
| `R` | Target drive, 1 at rest; relaxes at `ρ` toward `1 + s̄`, drained at `cₐ` while firing |
| `aᵢ`, `s̄` | Effective input `xᵢuᵢ`, which gates its synapse's update; `s̄` is the mean effective input of active synapses (freshness) |
| `wᵢ`, `w⁰ᵢ` | Net weight, unbounded (excitatory +, inhibitory −), and its resting value: the starting weight at first, then a slow average of `wᵢ` (consolidated). Normalized delta rule: the total correction does not grow with the number of active inputs; `[·]` is 1 when the condition holds |

| Parameter | Default | Meaning |
|---|---|---|
| `ρ` rho | 0.05 /s | Recovery of synapses; relaxation of the target |
| `cₐ` c_a | 0.1 /s | Depression of synapses and of the target while firing |
| `τ` tau | 3 s | Learning time constant |
| `β` beta | 0.05 | Hysteresis: sets the rhythm's period |
| `b` | 0.25 | Background bias, ≥ 0: below 1 it lowers the drive inputs must supply; above 1 the cell is a pacemaker. Random cells draw it in [1/6, 1.2] |
| `λ` lam | 3e-3 /s | Heterosynaptic forgetting: unused synapses relax to rest while the cell fires to input |
| `κ` kappa | 1e-4 /s | Consolidation: resting weights track the weights (about 3 h); `λ/κ` near 10 keeps memories |

| Constant or setting | Value |
|---|---|
| Threshold | 1 (the unit of drive) |
| Timestep `h` | 0.01 s; `uᵢ`, `v` by exact exponential steps; `R`, `wᵢ`, `w⁰ᵢ` by Euler steps; the latch by the activation used |
| Initial state | `R = 1`, `v = 1`, `y = 0`, `uᵢ = 1`; weights uniform in `w₀/density ± spread`, unclipped, and kept as resting weights (default `w₀ = 0`, spread 1; most presets `w₀ = 0.5`). Dividing by density keeps a pattern's starting drive independent of connectivity |

## Observed behavior [#observed]

From the [dashboard](/archive/dashboards/v3-cell) presets (weights start at 0.5 unless noted). Firing is the
share of stimulus time spent firing, at full resolution: first 10 s → last 60 s.

| Protocol | Firing | Weights at end |
|---|---|---|
| Top half, bottom half, top again, pause, top (120 s each) | Each new half 100% → 32%; top returns at 100% → 32% (forgotten toward the strong starting weights while the bottom drove firing), 42% after the pause | 0.08 |
| Sustained whole field, 20 min | 100% → 32%: 0.8 s on every 2.4 s | 0.01 |
| Sustained, `β = 0.2` | 100% → 37%: 3.7 s on every 9.7 s | 0.01 |
| Periodic flashes (2 s every 10 s) | 100% → 45% | 0.01 |
| Flashes, rest 2 min, flashes | 100% → 45%; after rest 88% → 45% | 0.01 |
| Sparse moving dot | 100% → 52% | Crossed pixels up to 0.5 |
| Sparse dot, random start | 5% → 52% | Unused weights keep their spread |
| Random noise | 100% → 81% | 0.05 [0.01, 0.11] |
| Cycle of five patterns | 100% → 39% (random start: 0% → 47%) | 0.03 [−0.12, 0.38] |
| Pacemaker (`b` 1.1): rest, top flashes, rest, new bottom, top | Every 8.7 s at rest; locks to the 10 s flashes (45% of each); new half 100%; top again 100% → 73% | 0.03 |
| Strong pacemaker (`b` 1.2), same protocol | Every 5.1 s throughout; flashes 100% → 13%; new half 100%, top again 100% → 73% | 0.03 |

## Open questions [#open]

Probes behind these notes: [design log §15](/archive/models/v3/design-log#questions).

| Question | Notes |
|---|---|
| Learned inhibition | Emerges for inputs that predict excess drive (a cue shown only with an overshooting compound reaches −1.2 total drive and suppresses other patterns too). Showing the cue alone turns it excitatory, like the Rescorla–Wagner rule, unlike animals |
| Extinction | Known single-cell limit, deferred to populations ([§16](/archive/models/v3/design-log#extinction)): shown alone, an inhibitor turns excitatory, and extinction erases rather than overlays learning |
| Sparse connections | Accepted limit: inputs reaching only a few connected synapses fire weakly; in a population, other cells cover them. Starting weights scale with 1/density, no longer clipped |
| Faint inputs | With no weight bounds, a synapse with a very faint input (`x` near 0) can learn a weight near `1/x`; the drive it adds stays bounded |
| Tonic cells | Cells with `ρ/cₐ` above about 1.5 fire non-stop: under constant firing the target stays above `1 − β`. Treated as a cell type |
| Never-learned novelty | Relies on unlearned weights sitting above learned ones; with small initial weights only "not seen recently" novelty remains. Forgetting slowly restores it for patterns not seen while others are |
| Forgetting toward strong starts | Forgetting returns unused synapses toward their resting weights; when those start far above threshold (presets: a half-field at 25× threshold), a few minutes of other input restore the burst. From near-threshold starts familiarity holds. The scale of initial weights is a design choice for populations |
| Dishabituation | Inverted: a new stimulus lowers the next response to a habituated one (60% → 52%). Its firing drains the cell's target `R`, so the next presentations learn down. A cell-level firing budget; arousal-like restoring would need a population or modulatory signal |
| Slow first learning | One exposure lowers a pattern's drive by about 23%, but learned drive settles just above threshold, so a 2 s probe still fires fully until about 10 exposures. Faster `τ` learns a new pattern within its own first presentation (novelty lost); a sparser set point costs activity and retention |
| Novelty contrast | Burst about 100% vs steady about 33%, set by `ρ/cₐ`: the steady share is `1/(1 + cₐ/ρ)` of `R`'s rates. Separate rates for `R` would set it independently for 1–2 more parameters; not adopted |
| Period sources | `β`, `b`, and the rates' scale all set the period. Fixed `β` narrows the spread of rhythms across cells (≈2.5× vs 4.5×); kept as a parameter |
| Strong pacemakers | Above about `b` 1.2 a pacemaker's own firing meets its target, so repeated input learns no weight and is ignored; only new input fires it. Random cells are capped at 1.2 |
| Pacemaker timing numerics | Discrete steps are first-order but with a large constant for pacemakers: a slow approach to threshold magnifies each step's error, about 0.05 s per cycle at `h` 0.01 |
| Activation | A binary on-state, not spikes: "firing rate" is the share of time on. A spiking output is a later step |

## Concepts carried from v2 [#concepts]

| Concept | v2 form | v3 form |
|---|---|---|
| Resource fatigue | Cell resource `R` scales the drive | Firing depresses the active synapses `uᵢ`; `R` becomes the target drive |
| Rhythm | Signs evidence through `p(R)` | Emergent: hysteresis plus depression and recovery; none imposed |
| Tags | Summed over a window | Instantaneous credit `xᵢuᵢ(R − d)`; no traces |
| Consolidation | Once per window, budget `\|R̄ − 0.5\|` | Continuous normalized delta rule |
| Signed weights | Net of excitatory and inhibitory populations | Kept |
| Unused-input decay | `λ`, during stimulus only | Dropped: no measured effect |

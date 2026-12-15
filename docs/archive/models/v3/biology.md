---
title: Biological Comparison
description: "How the v3 cell compares to a biological neuron on standard measures: what it reproduces, what it abstracts away, and what is missing."
date: 2026-12-08
model: v3
---

# The v3 cell against a biological neuron

> **Archived.** The current model is described under [Models](/models).

The v3 cell is an abstraction: no membrane potential, no spikes, no ion channels. This page
compares it with biological neurons on the measures neuroscience uses, to show which
behaviors it reproduces, which it abstracts away, and which are missing. Model values come
from the [v3 specification](/archive/models/v3), the [capacity study](/archive/studies/v3-capacity), and the
tests below (defaults, full resolution).

## Summary [#summary]

| Area | Match | Main gap |
|---|---|---|
| Habituation (Rankin et al. 2009 criteria) | 7 of 10 | Dishabituation inverted; no below-zero effect on the response |
| Short-term plasticity | Depression, stimulus-specific adaptation | Depression needs postsynaptic firing; no facilitation; 40× slower recovery |
| Long-term plasticity | Error-driven learning, heterosynaptic plasticity, consolidation, anti-Hebbian timing dependence | No Hebbian STDP; no slow homeostatic scaling |
| Intrinsic excitability | Threshold, bistability (plateau-like), pacemaking, entrainment | No membrane time constant, refractoriness, or noise |
| Output | Graded rate with input strength | Binary on/off episodes, not spikes; perfectly regular |
| Connectivity | Local learning rules | Signed weights break Dale's law (read as net E/I populations) |

## Time scales [#time]

The model runs in abstract time; its rates are slower than biology by one to three orders of
magnitude.

| Process | Neuron | v3 cell |
|---|---|---|
| Membrane integration | 10–30 ms time constant | None: drive is instantaneous |
| Output event | Spike, about 1 ms | Firing episode, about 0.8 s |
| Short-term depression recovery | About 0.1–1 s | `1/ρ` = 20 s |
| Spike-frequency adaptation | 50 ms to seconds | Onset episode 54 s to a step, then a rhythm |
| Learning | LTP induction over seconds to minutes; consolidation over hours | `τ` = 3 s per correction |
| Forgetting | Hours to years; interference | Heterosynaptic, `1/λ` ≈ 5 min of firing to other input; none during silence |
| Consolidation | Hours (early to late LTP) | `1/κ` ≈ 3 h |

## Electrophysiology [#ephys]

| Measure | Neuron | v3 cell |
|---|---|---|
| Resting state | Silent or spontaneous, about −70 mV | Silent (`b` < 1) or pacemaker (`b` > 1) |
| Threshold (rheobase) | Minimum current to fire | Drive 1 |
| Firing rate vs input (f–I curve) | Type I: rate rises continuously from zero; type II: jumps | Type I-like: share of time firing 7% → 41% for amplitude 0.1 → 2 |
| Latency to a step | Milliseconds to tens of ms | Zero |
| Adaptation to a step | Rate falls over tens of ms to seconds | Long onset episode (54 s), then 0.8 s on every 2.4 s (32%) |
| Regularity (interval CV) | Cortex about 0.7–1.2 (Softky & Koch 1993); pacemakers about 0.1 | 0: deterministic |
| Refractory period | 1–2 ms absolute | None; hysteresis `β` holds firing instead |
| Bistability / plateaus | Plateau potentials (e.g. NMDA, persistent Na⁺/Ca²⁺) | ✓ hysteresis latch: starts at 1, holds to `1 − β` |
| Offset response | Common (rebound) | None |
| Pacemaking | Intrinsic oscillators (SCN, thalamus, central pattern generators) | ✓ `b` > 1: period 5–26 s set by `b`, `β`, `ρ` |
| Entrainment, phase locking | Mode locking to periodic drive (Arnold tongues) | ✓ 1:1 near the own period, 1:2 faster; own period returns after |

## Habituation [#habituation]

Rankin et al. (2009) list ten defining characteristics.

| # | Characteristic | v3 cell |
|---|---|---|
| 1 | Repetition decreases the response to an asymptote | ✓ 100% → 45–58% of each flash |
| 2 | Spontaneous recovery with rest | ✓ 100% after 2 min |
| 3 | Re-habituation is faster (potentiation) | ✓ criterion after 3 presentations, vs more than 30 the first time |
| 4 | More frequent stimulation habituates faster or more | ✓ more: asymptote 33% at a 3 s period, 66% at 20 s; speed similar |
| 5 | Weaker stimuli habituate faster | ✓ 15–21 presentations vs 35; asymptote 20% vs 58% |
| 6 | Training past the asymptote slows recovery | ✗ for the response: weights settle, so 60 and 120 presentations recover alike. Its memory analog holds: practice makes memories survive interference ([§23](/archive/models/v3/design-log#consolidation)) |
| 7 | Generalizes to similar stimuli | ✓ new members of a learned family look familiar |
| 8 | Dishabituation: a novel stimulus restores the response | ✗ inverted: a novel stimulus lowers the next responses (52% vs 60%); its firing drains the target `R` ([§23](/archive/models/v3/design-log#dishabituation)) |
| 9 | Habituation of dishabituation | n/a |
| 10 | Long-term habituation | ✓ familiar after 10 min rest (42%) and unchanged after 1 h |

Stimulus specificity, the defining contrast with fatigue, holds: a new pattern bursts while a
familiar one stays habituated. The oddball contrast (82% vs 36%, index 0.39) lies in the range
reported for stimulus-specific adaptation in auditory cortex (Ulanovsky et al. 2003), and the
mechanism, depression of the active inputs, is the one proposed by Mill et al. (2011).

## Plasticity [#plasticity]

| Mechanism | Neuron | v3 cell |
|---|---|---|
| Short-term depression | Presynaptic: vesicle depletion with each input spike (Tsodyks & Markram 1997) | Conjunctive: depletes only while input is on and the cell fires |
| Short-term facilitation | Common at low release probability | Absent |
| Hebbian LTP/LTD, STDP | Coincidence of pre- and postsynaptic activity; ±20 ms timing windows | Anti-Hebbian: input overlapping firing depresses; input after firing potentiates less for about `1/ρ` ([§23](/archive/models/v3/design-log#stdp)); as in cerebellum-like structures (Bell et al. 1997) |
| Error-driven learning | Cerebellar climbing fibers; dendritic prediction of somatic firing (Urbanczik & Senn 2014) | ✓ normalized delta rule toward the target drive `R` |
| Sliding threshold (BCM) | Threshold for potentiation tracks recent activity | Related: `R` falls with recent firing, so the same drive learns down after activity |
| Heterosynaptic plasticity | Inactive synapses change when the cell is strongly driven by others (Chistiakova et al. 2014) | ✓ unused synapses relax to rest while the cell fires to other input |
| Homeostatic scaling | Multiplicative, over hours to days (Turrigiano 2008) | Fast additive homeostasis through `R` (seconds); no scaling |
| Intrinsic plasticity | Excitability adapts to activity | Absent: `b` and the threshold are fixed |
| Consolidation | Early to late LTP, protein synthesis | ✓ resting weights track the weights at `κ`; forgetting returns to them |

## Memory [#memory]

| Measure | Neuron | v3 cell |
|---|---|---|
| Familiarity coding | Perirhinal neurons respond less to familiar stimuli, for 24 h or more (Xiang & Brown 1998) | ✓ the same sign: learned patterns draw less firing; no decay over 1 h |
| Single-cell capacity | Not measured directly; recognition memory is a population property | About 100 sparse patterns at 100 synapses, 1000 at 1000 (AUC ≥ 0.75) |
| Interference | Both proactive and retroactive | Mostly proactive: new patterns come to look familiar |

## Desirable properties [#desirable]

Fidelity gaps (noise, spikes, Dale's law, membrane dynamics) are abstractions by design. These
are the gaps that bear on information processing, capacity, and stability.

| Property | Neuron | v3 cell | Why it matters |
|---|---|---|---|
| Fast first learning | Familiarity after a single exposure | About 10 exposures | Capacity: one-shot storage |
| Overtraining strengthens memory (below-zero) | Training past the floor slows recovery | ✓ for memory since §23: recall after interference 0.77 / 0.86 / 0.96 for 3 / 10 / 30 exposures | Stability: rehearsal should consolidate |
| Dishabituation | A novel event restores habituated responses | Inverted: lowers them, through the target `R` | Responsiveness after a change |
| Slow homeostatic scaling | Rates held in range over hours, relative weights kept | Fast target `R` only | Population stability with unbounded weights |
| Timing-dependent learning (STDP) | Sign set by input order relative to firing | Anti-Hebbian, one-sided window | Sequence and cause learning |

## References [#references]

| Reference | Topic |
|---|---|
| Rankin et al. 2009, *Neurobiol. Learn. Mem.* | Habituation revisited: ten characteristics |
| Softky & Koch 1993, *J. Neurosci.* | Irregular firing of cortical cells |
| Tsodyks & Markram 1997, *PNAS* | Short-term synaptic depression model |
| Ulanovsky, Las & Nelken 2003, *Nat. Neurosci.* | Stimulus-specific adaptation in auditory cortex |
| Mill, Coath, Wennekers & Denham 2011, *PLoS Comput. Biol.* | Depression-based model of SSA |
| Urbanczik & Senn 2014, *Neuron* | Learning by dendritic prediction of somatic spiking |
| Chistiakova et al. 2014, *Neuroscientist* | Heterosynaptic plasticity |
| Turrigiano 2008, *Cell* | Homeostatic synaptic scaling |
| Xiang & Brown 1998, *Neuropharmacology* | Familiarity neurons in perirhinal cortex |
| Bell, Han, Sugawara & Grant 1997, *Nature* | Anti-Hebbian timing-dependent plasticity in a cerebellum-like structure |

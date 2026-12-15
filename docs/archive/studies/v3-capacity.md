---
title: Model v3 Learning Capacity
description: "One v3 cell tells learned patterns from new ones for about 35–100 patterns at 100 synapses and 100–440 at 1000. The limit is proactive: new patterns come to look familiar. Memory does not decay over an hour."
date: 2026-12-07
model: v3
tags: [single-unit, memory, capacity, interference]
---

# Model v3 learning capacity

> **Archived.** The current model is described under [Models](/models).

A single cell has one output, so it cannot say *which* pattern it saw; it can respond less to
patterns it has learned than to new ones. This study measures how many patterns a
[v3](/archive/models/v3) cell can learn before that difference fades, and what sets the limit.

## Setup [#setup]

| Item | Value |
|---|---|
| Model | [v3](/archive/models/v3): B″ with the depressing bias, before forgetting was added (weights clipped to [−1, 1]); defaults unless noted |
| Inputs | Random binary patterns over `N` = 10, 100, 1000 synapses; size = share of inputs on (at least one) |
| Training | Each pattern 2 s on, 8 s gap, 3 exposures, interleaved in a new random order each round |
| Start | Rested cell, uniform weights `w₀ = 2/k` (capped at 1) for patterns of `k` inputs, so every new pattern starts at drive 2 + `b` |
| Response | Share of a 2 s probe spent firing, ties broken by latency |
| Discrimination | ROC AUC that a new pattern draws more firing than a learned one (0.5 = chance); capacity = largest `K` with AUC ≥ 0.75, interpolated in log `K` |
| Probes | Frozen: each probe runs on a copy of the trained cell (main). Live: probes in sequence with learning on |
| New patterns | Up to 200, never equal to a learned pattern; at most 200 learned patterns probed |
| Repeats | 5 seeds per condition (3 for the no-learning control); means shown |
| Reproduce | `python scripts/capacity.py PART [WORKERS]`, PART in curve, spacing, delay, overlap, interference, context, cells (under an hour in all on 10 workers) |
| Records | `results/v3-capacity/PART.json`: commit, parameters, settings, one row per case |

Changes from the proposal: starting weights scale with pattern size (at `w₀ = 0.5` a
one-input pattern can never fire); spacing varies the gap rather than massed vs interleaved;
exposures 3 and 10; no random-start or shuffled-label runs (the no-learning control gives
chance).

## Results [#results]

**Capacity** (`K` at AUC ≥ 0.75, 10 min after training)

| Size | `N` = 10 | `N` = 100 | `N` = 1000 |
|---|---|---|---|
| 5% | all patterns (one input each) | 99 | 435 |
| 10% | all patterns (one input each) | 77 | 366 |
| 20% | 12 | 72 | 218 |
| 50% | 13 | 34 | 98 |

**AUC by number of patterns** (`N` = 100, size 10%; responses learned / new)

| `K` | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.50 | 0.50 | 0.94 | 1.00 | 0.98 | 0.85 | 0.69 | 0.59 | 0.48 |
| Responses | 1.00 / 1.00 | 1.00 / 1.00 | 0.82 / 1.00 | 0.66 / 1.00 | 0.61 / 0.98 | 0.63 / 0.86 | 0.64 / 0.74 | 0.63 / 0.66 | 0.64 / 0.63 |

**Controls, time, and exposure**

| Test | Result |
|---|---|
| No learning (`τ` very large) | AUC 0.50 at every `K`: all familiarity is in the weights |
| Delay 0 s / 60 s / 10 min / 1 h | Unchanged after 60 s (e.g. `N` 100, `K` 50: 0.85 / 0.85 / 0.85 / 0.85); right after training, depression adds at most 0.06 |
| Live probes, first / second half of the test sequence | Small erosion: 0.85 → 0.78 / 0.77 (`N` 100, `K` 50); 0.86 → 0.73 / 0.79 (`N` 1000, size 50%, `K` 50) |
| Exposures, `K` = 1 (`N` 100 or 1000) | 3 exposures: AUC 0.50, the learned pattern still fires 100%. 10 exposures: AUC 1.00 |
| Gap between exposures, 8 → 200 s (`K` 1, 10 exposures) | Learned response 0.89 → 0.50: spaced exposure learns more |

**Overlap** (5 families of patterns, each member moves a share `q` of its prototype's inputs;
AUC of new members of a learned family / of a new family)

| `N`, `q` | `K` = 10 | `K` = 50 | `K` = 200 |
|---|---|---|---|
| 100, 0.1 | 0.78 / 0.98 | 0.58 / 0.99 | 0.52 / 1.00 |
| 100, 0.5 | 0.98 / 1.00 | 0.72 / 0.96 | 0.56 / 0.92 |
| 1000, 0.1 | 0.99 / 1.00 | 0.64 / 1.00 | 0.53 / 1.00 |
| 1000, 0.5 | 1.00 / 1.00 | 0.96 / 1.00 | 0.70 / 1.00 |

**Interference** (learn A, rest, learn B, rest; AUC)

| `N`, size, `K` | A before B | A after B | B after A | B alone |
|---|---|---|---|---|
| 100, 10%, 50 | 0.85 | 0.77 | 0.52 | 0.86 |
| 100, 50%, 10 | 0.98 | 0.98 | 0.59 | 0.98 |
| 1000, 10%, 50 | 1.00 | 1.00 | 0.65 | 1.00 |
| 1000, 10%, 200 | 0.88 | 0.86 | 0.50 | 0.87 |

**Context** (half the patterns learned together with a fixed context input on 10% of inputs;
all tested alone; responses paired / alone / new)

| `N`, size | `K` = 10 | `K` = 50 | `K` = 200 |
|---|---|---|---|
| 100, 10% | 0.83 / 0.73 / 0.95 | 0.86 / 0.61 / 0.84 | 0.60 / 0.60 / 0.62 |
| 1000, 10% | 0.95 / 0.72 / 1.00 | 0.93 / 0.63 / 1.00 | 0.81 / 0.64 / 0.84 |
| 1000, 50% | 0.68 / 0.69 / 0.94 | 0.68 / 0.73 / 0.76 | 0.73 / 0.76 / 0.76 |

**Random cells** (60 cells: rates and `β` ×/÷2, `b` log-uniform in [1/6, 1.2]; size 10%;
mean AUC by `ρ/cₐ`, `N` 1000, `K` 50)

| `ρ/cₐ` | < 0.35 | 0.35–0.5 | 0.5–0.75 | 0.75–1.1 | > 1.1 |
|---|---|---|---|---|---|
| Cells | 18 | 13 | 14 | 7 | 8 |
| AUC | 0.98 | 0.88 | 0.87 | 0.68 | 0.53 |

`ρ/cₐ` explains most of the spread (correlation −0.74 with AUC); `τ`, `β`, and `b` little
(|r| ≤ 0.16). The two pacemakers drawn did as well as responders (AUC 0.75–0.99 at `N` 1000).

## Findings [#findings]

1. **Capacity grows with synapses, about as `N^0.5`–`N^0.7`.** From 100 to 1000 synapses it rises
   3–6×: sparse patterns 77–99 → 366–435, half-field patterns 34 → 98.
2. **The limit is proactive: new patterns come to look familiar.** Learned patterns settle near
   the same response (about 0.63) at every `K`; what falls is the response to new ones (1.00
   → 0.63), because each pattern lowers the weights it shares. Learning B after A barely
   harms A (0.85 → 0.77 at most) but B is hardly learned (0.52 vs 0.86 alone).
3. **Memory does not decay.** Familiarity is unchanged from 60 s to 1 h; it lives entirely in
   the weights (the no-learning control is at chance). Testing with learning on erodes it a
   little, since every probe is also an exposure.
4. **A fresh cell learns slowly.** One pattern shown 3 times is not learned: a rested cell's
   target `R ≈ 1 + s̄ ≈ 2` keeps the learned pattern firing. Ten exposures, or a cell already
   active from other patterns, are enough. Spaced exposures learn more than closely repeated
   ones, as predicted (depression gates learning).
5. **Similar patterns generalize.** New members of a learned family look familiar; new
   families stay novel (AUC 0.92–1.00). The more members learned, the more the family as a
   whole is learned: prototype learning without being told the prototype.
6. **Context selects, in either direction.** With sparse patterns, those learned alongside a
   context fire *more* when tested alone (0.95 vs 0.72): the context carried part of the
   drive, so their own weights learned less, like overshadowing or blocking. With
   half-field patterns the effect is small and reversed.
7. **Cells near the tonic boundary remember little.** AUC falls from 0.98 to 0.53 as `ρ/cₐ`
   rises toward 1: a cell that fires most of the time responds alike to everything.

## Open questions [#open]

| Question | Notes |
|---|---|
| Proactive limit | Followed up in [design log §22](/archive/models/v3/design-log#forgetting): heterosynaptic forgetting (adopted, `λ` 1e-4) raises capacity to 81 / 459 sparse patterns at 100 / 1000 synapses and keeps memory through an hour of silence |
| Slow first learning | A rested cell aims its drive at about 2, so a single new pattern needs many exposures. A lower resting target does not help ([§22](/archive/models/v3/design-log#forgetting)): the limit is `τ` |
| Selectivity sign | Context raises or lowers later responses depending on relative size; whether populations can read either is a Phase 2 question |
| Random cells | About 40% of random cells (high `ρ/cₐ`) are poor memories; in a population they may serve as rate or timing cells instead |
| Larger `N` | Capacity per synapse falls with `N` (0.3–1 → 0.1–0.4 patterns per synapse from 100 to 1000); worth checking at 10,000 once runs are cheaper |

---
title: Introduction
description: What the Adaptive Regulatory Learning Unit is, the ideas behind it, and the terms used across this site.
---

# Introduction

**In short:** model-arlu tests whether a single neuron can learn from local signals alone when
every change it makes draws on one finite resource pool. The current model, [v1](/models/v1),
collects signed evidence on each synapse according to an internal rhythm, then
consolidates it competitively. Its first study shows bounded, reversible learning whose sign
is set by stimulus timing. It also shows three issues to resolve next: the hard threshold
chatters, learning ignores firing, and small stimuli cannot reach the threshold.

## Overview [#overview]

model-arlu explores one question: can a neuron learn using only local signals and a
finite resource budget, without a global error or a learning-rate schedule?

The Adaptive Regulatory Learning Unit (ARLU) is a minimal neuron with one shared resource
pool. Each synapse holds a persistent weight and a signed tag of pending evidence. A
temporal preference decides whether new evidence is positive or negative; consolidation
shares a resource-limited budget among all tags and consumes them. Behaviors are not
programmed; the goal is to see what emerges, and where it fails.

| Start here | To |
|---|---|
| [Dashboard](/dashboard) | Run stimulus protocols on the neuron and watch it adapt |
| [Framework](/framework/overview) | See how the code is organized and inspect a run |
| [Models](/models) | Read the equations of each model version |
| [Studies](/studies) | Review dated results and failure modes |
| [Background](/background) | Read the research motivation and roadmap |

## Key concepts [#concepts]

| Concept | Summary |
|---|---|
| Central hypothesis | Learning changes future resource demand; available resources regulate learning |
| Finite resource pool | Firing and consolidation both drain `R`; it recovers continuously |
| Signed tags | Pending evidence per synapse, in `[−1, 1]`; consumed when consolidated |
| Temporal preference | A fixed rhythm `p(t)` sets the sign and size of new evidence |
| Competitive consolidation | All tags share one budget `≤ ηR`; more tags means less each |
| No passive decay | Weights change only through new, contradicting evidence |
| Locality | Each synapse sees only its own input, its tag, the rhythm, and `R` |
| Negative results count | Failures are recorded as findings, not tuned away |

## Definitions [#definitions]

| Term | Meaning |
|---|---|
| `x` | Input to one synapse; here one pixel of a 10×10 stimulus |
| `y` | Activation, 0 or 1: on when `R Σ w x` reaches the threshold |
| `R` | Available resources in `[0, 1]`; 1 is fully replenished |
| `z` | Signed tag: evidence for strengthening (+) or weakening (−) a weight |
| `w` | Persistent weight in `[0, 1]` |
| `p` | Temporal preference in `[−1, 1]`: the rhythm tags move toward under input |
| `q` | Allocated consolidation capacity: moves `w` and consumes `z` |
| `θ = sN` | Fixed threshold: fraction `s` of the largest possible drive |
| Phase alignment | When a stimulus arrives relative to `p(t)`; decides the sign of learning |
| Contradiction | Evidence of the opposite sign; the only way weights are forgotten |
| Fatigue | Firing drains `R`, which scales down the drive until firing stops |
| Protocol | A sequence of stimulus blocks run from rest, e.g. flash, rest, flash |
| Model version | A frozen set of equations; studies name the version they ran on |

---
title: Introduction
description: What the Adaptive Regulatory Learning Unit is, the ideas behind it, and the terms used across this site.
---

# Introduction

**In short:** model-arlu tests whether a single neuron can learn from local signals alone when
every change it makes draws on one finite resource pool. The current model, [v2](/models/v2),
collects signed evidence on each synapse from an internal rhythm that resource depletion
shifts toward pruning, and resource excess toward growth. Once per window, the distance of
average resources from equilibrium sets how much the weights change. Its
[first study](/studies/v2-baseline) shows steady input settling at a target firing rate;
sparse input and fully rested cells remain under-regulated.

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
| Central hypothesis | A cell regulates its own activity: learning moves it toward resource equilibrium |
| Finite resource pool | Firing drains `R`; it recovers continuously; learning costs nothing |
| Signed tags | Pending evidence per synapse, in `[−1, 1]`; consumed when consolidated |
| Temporal preference | A rhythm `p(t)`, biased by `R`, sets the sign of new evidence |
| Windowed consolidation | Each window's budget `\|R̄ − 0.5\|` is shared by all tags; more tags means less each |
| No passive decay | Weights change only at window ends, from evidence collected during stimulus |
| Locality | Each synapse sees only its own input, its tag, the rhythm, and `R` |
| Negative results count | Failures are recorded as findings, not tuned away |

## Definitions [#definitions]

| Term | Meaning |
|---|---|
| `x` | Input to one synapse; here one pixel of a 10×10 stimulus |
| `y` | Activation, 0 or 1: on when `R Σ w x` exceeds 1 |
| `R` | Available resources in `[0, 1]`; 1 is fully replenished |
| `z` | Signed tag: evidence for strengthening (+) or weakening (−) a weight |
| `w` | Net weight in `[−1, 1]`: excitatory (+) or inhibitory (−) |
| `p` | Temporal preference in `[−1, 1]`: the rhythm, biased by `R`, that signs new evidence |
| `q` | A tag's share of the window budget: moves `w` toward +1 or −1 |
| `W` | Learning window: tags collect over `W` seconds, then consolidate |
| Phase alignment | When a stimulus arrives relative to `p(t)`; decides the sign of learning |
| Contradiction | Evidence of the opposite sign; with depletion-driven pruning, how weights weaken |
| Fatigue | Firing drains `R`, which scales down the drive within seconds |
| Protocol | A sequence of stimulus blocks run from rest, e.g. flash, rest, flash |
| Model version | A frozen set of equations; studies name the version they ran on |

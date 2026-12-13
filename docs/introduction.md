---
title: Introduction
description: What the Adaptive Regulatory Learning Unit is, the ideas behind it, and the terms used across this site.
---

# Introduction

**In short:** model-arlu tests whether a single neuron can learn from local signals alone when
its synapses and activity must stay sustainable. The current model, [v3](/models/v3) (draft),
is purely continuous: firing depresses the synapses that drove it, so novel input bursts and
familiar input settles into steady rhythmic firing. A target drive rises with fresh input,
relaxes at rest, and is drained by firing; the weights learn toward it, so the firing rate and
rhythm emerge without a set point. The last pinned model,
[v2](/models/v2), and its [baseline study](/studies/v2-baseline) remain the recorded reference.

**Current focus (since 2026-12-10):** what cells can compute rather than how closely they match
biology. Small random circuits of one simple [cell](/models/candidates/estimator) learn side by side,
and the most accurate one answers. See [circuits and populations](/models/candidates/circuits). The
rest of this page describes the earlier single-neuron model.

## Overview [#overview]

model-arlu explores one question: can a neuron learn using only local signals and a
finite resource budget, without a global error or a learning-rate schedule?

The Adaptive Regulatory Learning Unit (ARLU) is a minimal neuron with a target drive,
a resource per synapse, and a signed weight per synapse. Each synapse's weight moves to
close the gap between the drive and the target, in proportion to its effective input.
Behaviors are not programmed; the goal is to see what emerges, and where it fails.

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
| Central hypothesis | A cell regulates its own activity and synapses sustainably, not maximally |
| Short-term depression | Firing depresses the synapses whose input is on; they recover continuously |
| Habituation | New input bursts; familiar input settles into steady rhythmic firing |
| Emergent rhythm | Firing starts at drive 1 and stops below `1 − β`; depression ends each episode, recovery starts the next |
| Target drive | `R` grows under fresh input and is drained by firing; the drive should match it |
| Credit | Each synapse's learning signal: its effective input times the target error `R − d` |
| Consolidation | Weights follow the credit, normalized so many inputs share one correction |
| Locality | Each synapse sees its input and resource, the drive, the target, and the cell's firing |
| Negative results count | Failures are recorded as findings, not tuned away |

## Definitions [#definitions]

| Term | Meaning |
|---|---|
| `x` | Input to one synapse; here one pixel of a 10×10 stimulus |
| `d` | Drive: `Σ wᵢuᵢxᵢ + bv`, with a background bias `b` that depresses like a synapse (resource `v`); above 1 the cell is a pacemaker |
| `y` | Activation, 0 or 1: on when `d` reaches 1, off when it falls below `1 − β` |
| `R` | Target drive, 1 at rest |
| `uᵢ` | Synaptic resource in `[0, 1]`; depressed while the cell fires and its input is on |
| `w` | Net weight, unbounded: excitatory (+) or inhibitory (−); unused weights relax back while other inputs are on |
| `τ` | Trace and correction time constant |
| Protocol | A sequence of stimulus blocks run from rest, e.g. flash, rest, flash |
| Model version | A frozen set of equations; studies name the version they ran on |

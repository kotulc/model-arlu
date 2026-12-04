---
title: Introduction
description: What the Adaptive Regulatory Learning Unit is, the ideas behind it, and the terms used across this site.
---

# Introduction

## Overview [#overview]

model-arlu explores one question: can a neuron learn using only local signals and a
finite resource budget, without a global error or a learning-rate schedule?

The Adaptive Regulatory Learning Unit (ARLU) is a minimal rate neuron with one shared
resource pool. Three plasticity processes draw on that pool, and each is gated by how
much remains. Behaviors such as habituation and memory consolidation are not
programmed; the goal is to see whether they emerge, and where they fail.

| Start here | To |
|---|---|
| [Dashboard](/dashboard) | Run stimulus protocols on the neuron and watch it adapt |
| [Guide](/framework/guide) | See how the code is organized and inspect a run |
| [Model](/framework/model) | Read the equations and default parameters |
| [Findings](/studies) | Review dated results and failure modes |
| [Concept](/background) | Read the research motivation and roadmap |

## Key concepts [#concepts]

| Concept | Summary |
|---|---|
| Central hypothesis | Learning changes future resource demand; available resources regulate learning |
| Finite resource pool | Activity and plasticity both consume `R`; it recovers slowly at rest |
| Resource-gated rates | Depletion speeds suppression; plenty speeds association and consolidation |
| Three timescales | Fast suppression, transient association, slow persistent weights |
| Locality | Each synapse sees only its own input, the neuron's output, and `R` |
| Emergent regimes | No modes are coded; rest, learning, and overload arise from the equations |
| Negative results count | Failures are recorded as findings, not tuned away |

## Definitions [#definitions]

| Term | Meaning |
|---|---|
| `x` | Input to one synapse; here one pixel of a 10×10 stimulus |
| `y` | Activation (firing rate), the neuron's output in `[0, 1]` |
| `R` | Available resources in `[0, 1]`; 1 is fully replenished |
| `h` | Suppression: temporary, input-specific reduction of a synapse's effect |
| `z` | Association: short-lived trace of an input coinciding with output |
| `w` | Persistent weight: slow memory consolidated from `z` |
| `w_eff` | Effective weight `(w + z) e^(−h)`; what the input actually sees |
| `θ` | Threshold the net drive must exceed before `y` rises |
| `C` | Mean plasticity magnitude across synapses; its cost drains `R` |
| Habituation | Declining response to a repeated stimulus |
| Spontaneous recovery | Response returning after rest |
| Consolidation | Transient associations becoming persistent weights |
| Spacing effect | Spread-out training producing more lasting change than massed training |
| Protocol | A sequence of stimulus blocks run from rest, e.g. flash, rest, flash |

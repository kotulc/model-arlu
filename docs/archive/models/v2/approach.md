---
title: Approach
description: "Why model v2 drops learning costs and learning rates: a cell that regulates its own activity through windowed, rhythm-signed evidence."
model: v2
---

# Approach: a self-regulating cell with few parameters

> **Archived.** The current model is described under [Models](/models).

The goal is the smallest model that shows the regulation any viable cell should have: it
fires neither too much nor too little for the input it receives. Each cell draws a handful of
intrinsic parameters at random; everything else is derived or regulated, so differences
between cells come from those draws and from experience, not from tuning. This is a
computational hypothesis, not a validated biological model.

## Design principles [#principles]

| Principle | Consequence |
|---|---|
| Fewest parameters and assumptions | Each new mechanism must be parameter-free or reuse an intrinsic parameter; new ones are flagged |
| Random intrinsic parameters | Recovery `ρ`, drain `cₐ`, rhythm `f`, `φ`, window `W`, decay `λ`, initial weights, connectivity |
| Derived regulation | Bias, threshold, target duty, update size, and competition follow from the state |
| Learning is not metabolically charged | Resources measure activity; they are not spent on consolidation |
| Stimulus time only | Every sum, mean, and decay counts only steps with a stimulus |

## Two signals, two timescales [#signals]

| Signal | Scope | Source | Role |
|---|---|---|---|
| Short-term activity | Instant | `R`: drained at a fixed rate by firing, recovers | Fatigue: scales the drive; sustained firing empties it |
| Direction | Per synapse, per step | Tag: input × (rhythm biased by `R` + firing against target `y* − y`) | Which synapses change, and which way |
| Homeostatic error | Whole cell, per window | Mean `R` during stimulus vs. 0.5 | How much the cell changes this window |
| Competition | Per window | Tags share one budget | Strongly tagged synapses take more of it |
| Disuse | Per synapse, during stimulus | Input absent while others are active | Slow decay toward 0 |

The rhythm is the cell's temporal identity: inputs that arrive in its positive phase gather
positive evidence. Resources bend that identity, and the firing term credits the inputs that
were active when the cell over- or under-fired. Near equilibrium the phase decides.

## Choices that remove parameters [#choices]

| Choice | Replaces | Reason |
|---|---|---|
| Threshold fixed at 1 | `θ = sN`, then a tunable `θ` | The unit of drive; with `w, x, R ≤ 1` two inputs are needed |
| Bias `b = ln(R/(1−R))` | A static bias `b` | Derived, zero at equilibrium; unclipped, so no extra constant |
| Target duty `y* = ρ/(2cₐ)` | A target rate | Derived: the firing fraction that holds `R` at 0.5 |
| Budget `\|R̄ − 0.5\|` per window | Learning rate `η` | The distance from equilibrium is the learning signal; `W` sets the pace |
| Fixed drain `cₐy` | Drain `cₐRy` | Repeated firing can empty `R`; with `∝ R` it floored at `ρ/(ρ + cₐ)` |
| No consolidation cost | `c_w` | Arbitrary; consolidation is a background process |
| Signed weights | `w ∈ [0, 1]` | A net weight stands for populations of excitatory and inhibitory synapses being recruited |

`λ` is the one added mechanism with its own parameter: pruning of inputs that stay unused
while the cell is stimulated.

## Limits [#limits]

| Limit | Detail |
|---|---|
| Brief stimuli | Firing within a short stimulus is all-or-nothing, so `R̄` depends on `cₐ` and timing more than on weights |
| Rhythm at rest | A fully rested cell that does not fire ignores phase |
| Hard threshold | Equilibrium under steady input sits on the threshold, where `y` toggles every few steps |
| Single cell | Population effects (connectivity, inhibition between cells) are out of scope |

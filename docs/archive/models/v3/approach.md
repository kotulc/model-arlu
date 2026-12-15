---
title: Approach
description: "Why v3 starts over as a continuous model, and the principles it keeps from v2."
model: v3
---

# Approach: continuous first, then derive

> **Archived.** The current model is described under [Models](/models).

v2 grew by adding mechanisms to a windowed model. Its late sketches pointed to a different
core: per-synapse fatigue for habituation, and a rhythmic drive target for timing and
learned inhibition. v3 rebuilds around these ideas from scratch.

## Method [#method]

| Step | Purpose |
|---|---|
| 1. Continuous baseline | Every quantity is an ODE; no windows, batches, or step-dependent rules |
| 2. Settle traits | Check sustainability, habituation, temporal structure, graded weights, competition |
| 3. Derive an efficient model | Window or batch the settled dynamics; validate it against the continuous baseline |

## Principles [#principles]

| Principle | Consequence |
|---|---|
| Fewest parameters and assumptions | Each mechanism is parameter-free or reuses an intrinsic parameter; new ones are flagged |
| Random intrinsic parameters | Cell parameters can be drawn per cell; everything else is derived or regulated |
| Sustainability, not maximization | Regulation balances activity and synapses; nothing grows without limit |
| Signed weights | A net weight stands for recruited excitatory and inhibitory populations |
| Biological plausibility as a guide | A computational hypothesis, not a validated biological model |

## Evidence from v2 sketches [#evidence]

| Finding | Implication for v3 |
|---|---|
| Cell-wide fatigue cannot produce novelty responses | Habituation needs per-synapse fatigue |
| Per-synapse fatigue silences sustained input; homeostasis then reads under-activity | Learning must count effective input `xᵢuᵢ` |
| Homeostasis alone finds the cheapest weights; no inhibition is learned | Inhibition needs a reason: a target the drive must undershoot |
| Pushing weights apart saturates them at ±1 | Differentiation must be bounded by the target, not run open-loop |
| A rhythmic drive target learns timing and some inhibition | Make the target the core learning signal |
| One global gate released all frozen traces at once (first v3 baseline) | Credit is local: each synapse is gated by its own input |
| A silent cell cannot fire again by excitability alone; full depression silences sustained input (v3) | Homeostasis must act through the learning target; depression is partial; the rhythm also times firing |
| An explicit homeostatic variable with its own rate cycled and added parameters (v3) | One sensitivity `R` scales the drive and biases the target; the firing rate emerges from its balance |
| An imposed rhythm silenced input at its trough (v3) | No imposed rhythm: `R` is the target drive itself |
| Without hysteresis the drive sits at threshold and flickers: a rate, not a rhythm (v3) | Firing hysteresis `β`; depression ends each episode, recovery starts the next |

The last row comes from the v3 baseline itself. Details are in the [design log](/archive/models/v3/design-log) and the
[v2 design log](/archive/models/v2/design-log#iteration).

---
title: Experimental Roadmap
description: "Single-unit tests, population experiments, and coarse-graining."
---

# Experimental roadmap

> **Archived.** The current model is described under [Models](/models).

## Phase 1: single-unit dynamics

Implement deterministic simulations with configurable parameters, simultaneous state updates and full state histories. Verify numerical convergence, bounds and reproducibility. Avoid tuning solely to obtain anticipated behaviors.

| Test | Stimulus | Hypothesis or question |
|---|---|---|
| Rest | Zero input | Recovery; silence or regular spontaneous events (a pacemaker) |
| Impulse | Brief pulse | Bounded response and recovery |
| Habituation | Sustained stimulation | Declining responsiveness and consumption |
| Spontaneous recovery | Stimulate, rest, repeat | Restored responsiveness |
| Intensity | Sweep input amplitude | Stronger adaptation under overload |
| Association | Repeated or correlated inputs | Transient and persistent reinforcement |
| Noise | Independent stochastic inputs | Susceptibility to uninformative learning |
| Competition | Alternating input subsets | Differentiation and interference |
| Distribution shift | Replace trained patterns | Adaptation versus forgetting |
| Deprivation | Reduce recovery rate temporarily | Graceful degradation and recovery |
| Consolidation | Training followed by rest | Persistence or loss of transient tags |
| Retention | Extended rest and recall | Persistent response selectivity |
| Spacing | Massed versus spaced pulses | Resource-mediated learning efficiency |
| Specificity | Habituate A, then probe B | Input-specific suppression |

Planned studies for the continuous model ([v3](/archive/models/v3)):

| Study | Question |
|---|---|
| Learning capacity | How many patterns can one cell learn and tell apart, over a range of input sizes, overlaps, and time spans? Where does interference set in? [First study](/archive/studies/v3-capacity) |
| Discrete/batch model | Derive a cheaper windowed or batch update from the continuous model once its dynamics settle; check it reproduces the traits |

Use matched exposure and initial conditions where relevant. For associative tests, match input marginal rates and vary correlation structure; the minimal Hebbian rule may not distinguish informative correlation from common activation. Evaluate memory with frozen-plasticity probes as well as normal adaptive behavior.

## Metrics and controls

Measure activation, habituation, recovery, resource depletion, integrated consumption, transient and persistent weight changes, memory retention, interference and adaptation speed. Assess information encoding using held-out pattern discrimination, lagged input reconstruction, mutual information and simple readout performance. Compare efficiency at matched task performance or resource budgets. Analyze Pareto tradeoffs rather than optimizing a single aggregate objective.

Compare fixed-weight leaky integrators, conventional Hebbian learning, resource-independent plasticity, and ablations of suppression, transient association, consolidation and plasticity costs. Sweep recovery rates, learning-rate ratios, decay constants, stimulation regimes and consolidation exponent. Report instability and failures.

## Phase 2: populations

![Subcritical activity decays, near-critical activity propagates richly, supercritical activity runs away](/_assets/diagrams/criticality.svg "inline")

Start with populations of random cells: intrinsic parameters (for v3 `ρ`, `cₐ`, `τ`, `β`, `b`, `λ`, `κ`) drawn within bounds, so differentiation emerges from the spread rather than from tuning. Then connect units with spatially constrained recurrent connectivity. Study the pacemaker subset (random cells with bias `b > 1` fire on their own and entrain to input, [v3 design log](/archive/models/v3/design-log#vbias)) as a coordination signal. Revisit single-cell limits that need other cells: extinction that overlays rather than erases learning, and inhibitors that persist when shown alone ([v3 design log](/archive/models/v3/design-log#extinction)). Introduce propagation delays and, as justified, inhibitory interactions. Investigate emergent differentiation, assemblies, temporal coordination, recurrent memory, integration and resource competition.

Measure branching ratios, avalanche statistics, Lyapunov exponents or perturbation responses, effective dimensionality, transfer entropy and temporal memory/readout performance. Use finite-size and null-model controls. Criticality is a candidate emergent regime, not a universal requirement or proof of learning. High synchrony can reduce differentiation; high information content need not imply useful representations.

## Phase 3: scale invariance

Define observable population-level activation, resource availability and effective plasticity. Fit the same class of regulatory equations to aggregated dynamics and test out-of-sample predictions under changed stimuli, topology and population size. Compare against alternative coarse-grained models and quantify residuals, memory effects and any additional required state variables.

Distinguish simply constructing a hierarchical model from demonstrating that its effective dynamics emerge through aggregation. Failure of a scalar resource or activation state to close the population dynamics is an informative result.

## Milestones

1. Reproducible single-unit implementation and behavioral characterization.
2. Controlled comparisons and parameter sensitivity analysis.
3. Recurrent population simulation and information-processing evaluation.
4. Coarse-grained model and explicit scale-invariance tests.

The overarching goal is to identify which local regulatory mechanisms are sufficient for stable, efficient and useful adaptive learning, and where additional mechanisms become necessary.

---
title: Approach
description: "Why model v1 looks the way it does: motivation, development steps, biological motivation, and scope."
model: v1
---

# Approach: a locally regulated adaptive neuron

> **Archived.** The current model is described under [Models](/models).

## Motivation

The working hypothesis is that useful cognitive organization can emerge from local constraints, spatial connectivity and temporal interactions, without reproducing every molecular mechanism. Model a neuron as a local adaptive system balancing responsiveness, connectivity, and finite resources. Begin with single-neuron experiments; extend to controlled populations and then bounded randomized populations. This is a computational hypothesis, not a validated biological neuron model.

## Development process

1. **Initial model:** separate transient association and suppression states per synapse, persistent weights, and shared neuronal resources. Resource-dependent learning rates and passive decay were initially considered.
2. **Consolidation:** inspired by synaptic tagging and capture (STC), use local eligibility and shared capacity. Prefer resource availability to positive resource recovery rate: recovery-only gating would prevent consolidation at full resources and could self-inhibit. Normalize allocated capacity across synapses to introduce competition without a threshold or separate consolidation rate.
3. **Resource accounting:** activation and consolidation share abstract metabolic headroom, with independently configurable costs. Charge for allocated consolidation, even when a weight is saturated. This is not a literal ATP or plasticity-protein model.
4. **Signed evidence:** replace separate transient association/suppression states with one bounded signed tag. Tags represent pending weight modifications, not permanent preferences. Contradictory stimulation overwrites evidence; consolidation consumes evidence whether or not it can change a weight. No independent passive tag or weight decay.
5. **Temporal differentiation:** a fixed sinusoidal preference (frequency, phase, bias) controls both sign and magnitude of the tagging target. Resources also attenuate activation, approximating reversible fatigue without another state. Fixed oscillations are temporal preferences, not self-organizing oscillatory attractors; entrainment is deferred.
6. **Activation:** derive a fixed threshold from the maximum possible aggregate synaptic weight and a normalized threshold fraction. This fraction is not a guaranteed firing sparsity; investigate observed sparsity and information gain.
7. **Numerics:** continuous equations are the reference. Use bound-preserving exponential integration, and optionally defer weight commits over windows for computational convenience. Window length and timestep are execution settings, not neuron parameters.

## Biological motivation and limitations

- Synaptic tagging/capture motivates local eligibility and shared plasticity-related resources; cross-tagging motivates common machinery for potentiation and depression. Biological tags expire, unlike this model's consumption-only persistence in the absence of stimulation.
- Electrical signaling and plasticity both require energy, but local energy supply and specialized proteins are distinct; one resource pool is a deliberate abstraction.
- Short-term synaptic depression and spike-frequency adaptation motivate reversible attenuation. The resource gate does not reproduce vesicle or ion-channel dynamics.
- Phase-dependent plasticity and intrinsic resonance motivate signed oscillatory preferences; actual plasticity also depends on pre/post timing, cell type, network state and molecular context.
- Literature leads discussed: Frey & Morris (1997), *Synaptic tagging and long-term potentiation*; Sajikumar & Frey (2004), *Late-associativity, synaptic tagging, and the role of dopamine during LTP and LTD*; Huerta & Lisman (1995), theta-phase-dependent plasticity. These are leads, not a newly verified bibliography. The conversation's citations were not independently retrieved for this export.

## Experimental trajectory

Start with explicitly configured single neurons: verify boundedness, resource fatigue/recovery, phase-selective signed tagging, competition, consumption at saturation, contradictory learning and temporal resolution. Then compare populations with controlled differences in frequency/phase/bias. Finally randomize bounded parameters and investigate specialization, connectivity and coordination. Defer adaptive oscillators, dendritic compartments and separate plasticity resources until experiments justify them.

## Scope boundaries

No claim that eight parameters are uniquely minimal, that fixed sinusoids are emergent rhythms, or that bound preservation guarantees accuracy or dynamical stability. The current tagging rule is driven by input, phase and resources, not explicitly by postsynaptic firing; this is an important experimental assumption. See the [model v1 specification](/archive/models/v1) for equations and the [design log](/archive/models/v1/design-log#handoff) for the implementation handoff.

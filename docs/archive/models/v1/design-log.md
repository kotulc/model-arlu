---
title: Design Log
description: "The design conversation that produced model v1, condensed, plus the implementation handoff."
date: 2026-12-04
model: v1
---

# Design log: from v0 to v1

> **Archived.** The current model is described under [Models](/models).

This is a chronological, transcript-style record of the supplied conversation. User turns are reproduced as written (except selected-text markup); assistant turns are condensed to preserve decisions, equations and reasoning. Interactive graphs and original inline citation markers are omitted. It is not a verbatim export of the full chat UI. Earlier related conversations are background, not included as transcripts. Superseded equations are retained here for historical context; use the [model v1 specification](/archive/models/v1) for implementation.

## 1. Initial state and update mechanism

**User:** I want to unpack and check my understanding of the regulatory model proposed in the previous chat, specifically the update mechanism and dynamic learning rates. Am I correct in assuming the dynamics were based on the assumption that transient short term learning (association and suppression) are running/dynamic state values associated with each weight? These values are calculated based on the previous step? Consolidation/weight updates apply to every step as well?

**Assistant (condensed):** Yes. The initial continuous model, discretized by Euler, has per-synapse transient association z, suppression h, persistent weight w, and shared resource R and activation y. Effective weight was `(w+z) exp(-h)`. Updates were:

```math
h_i^{t+1}=h_i^t+\Delta t[\eta_h(1-R)x_i-\lambda_h h_i]
```
```math
z_i^{t+1}=z_i^t+\Delta t[\eta_zRx_iy-\lambda_z z_i]
```
```math
w_i^{t+1}=w_i^t+\Delta t[\eta_wR^2z_i-\lambda_w w_i]
```

All states update each step from the previous state. Effective learning rates are eta_h(1-R), eta_z R and eta_w R². Suppression dominates under depletion; consolidation can persist during recovery. Quadratic scaling is a hypothesis, not an established biological relationship.

**User:** What are lambda and n in the Euler integration equations?

**Assistant:** Lambda is a decay rate; its inverse is the decay time constant. Eta (not n) is the base learning rate; multiplying by R produces a dynamic effective learning rate. This separates learning from forgetting.

## 2. Discrete consolidation windows

**User:** I am curious what the implications would be for processing consolidation/weight updates in batches of steps instead of every time step? This would make updates aggregates over a given window of steps

**Assistant (condensed):** Continue updating transient states and resources while holding persistent weights fixed for N steps. The historical candidate was:

```math
\Delta w_i=\Delta t\sum_{t=1}^{N}[\eta_wR_t^2z_i^t-\lambda_ww_i]
```

Apply resource modulation before aggregation to preserve temporal relationships. Delayed feedback may improve stability but large windows can cause large changes; fewer commits need not mean fewer operations. Summation approximates integrated learning; an unscaled mean changes effective learning speed. Initially compare summed aggregation across window sizes. Resource-triggered windows were another possibility.

## 3. Parameter reduction

**User:** I am all for eliminating additional parameters/constants, is it possible to define/regularize/normalize thresholds and dynamic learning rates in such a way that a lot of these additional parameters are eliminated?

**Assistant (condensed):** Normalize states; derive saturation from remaining capacity. Share eta across suppression, association and consolidation, initially modulated by (1-R), R and R². Couple reinforcement and decay using `ds/dt=eta(g-s)` toward a bounded target. Proposed recovery-gated consolidation `dw/dt=eta R [dR/dt]_+ z(1-w)` could eliminate windows, but would prevent consolidation at stable high R. Preserve distinctions only where experimentally useful. Candidate fundamental parameters: plasticity, recovery and consumption rates.

## 4. Biological consolidation and competitive allocation

**User:** I would like to take each set of parameters in turn and examine options and evidence for and against some regulatory mechanism, i think resources and resource costs is our most abstract concept and we can keep costs as parameters but lets start with consolidation and what we know about how biological neurons consolidate and the likely mechanisms for regulating consolidation

**Assistant (condensed):** Synaptic tagging and capture separates local molecular tags, activity-induced production of plasticity-related proteins, and capture by eligible synapses. Weak stimulation can become persistent with strong stimulation of another pathway. Candidate mechanisms include association strength, resource availability, recovery, temporal integration and competition. Biological caveats: proteins are not equivalent to metabolic energy; competition can be dendritically local; no universal consolidation window is established.

Candidate drives:

- A: `R z_i`
- B: `R z_i²`
- C: `R [dR/dt]_+ z_i`
- D: `R z_i / (1 + sum_j z_j)`

Preferred candidate (section 5 of original answer):

```math
\dot w_i=\eta R\frac{z_i}{1+\sum_j z_j}(1-w_i)
```

This bounds aggregate allocation, introduces competition and saturation without extra tunable thresholds. Test whether availability alone is sufficient before introducing a specialized protein pool.

**User:** Curious about rule C: is there evidence consolidating happens strictly in recovery periods vs maybe fully recovered?

**Assistant (condensed):** No compelling evidence for strictly recovery-gated consolidation. Tagging experiments support availability of plasticity-related resources. Recovery-only gating yields zero consolidation both at full resources and while high resources decline; consolidation could inhibit itself through its own consumption. Prefer availability so rest favors learning naturally without being an explicit gate.

## 5. Shared resource pool and costs

**User:** Agreed. I prefer your rule spelled out in 5. Regarding resource consumption, is there any evidence that consolidation draws from the same pool as cell activation? this is the next assumption I would like to question.

**Assistant (condensed):** Activation and plasticity share metabolic energy requirements, but plasticity also relies on specialized proteins and molecular machinery. Spatial compartmentalization and activity-dependent production argue against a literal single pool. A theoretical estimate attributed to Karbowski (2019) compared plasticity energy costs to fast excitatory transmission (4–11%); it is not a direct measurement of consolidation and should not be used as a calibrated parameter. Retain one abstract metabolic-headroom variable and distinct costs:

```math
\dot R=\rho(1-R)-c_ay-c_w\sum_i|\dot w_i|
```

Compare negligible, smaller and comparable consolidation cost regimes. The cost equation is later revised to charge allocation rather than weight change, and activation drain is made R-proportional.

## 6. Association and suppression

**User:** agreed. What is the next set of parameters to investigate?

**Assistant (condensed):** Examine induction, persistence, resource dependence, coupling and saturation of transient association and suppression. The historical equations had separate learning rates and decay constants. Start with whether suppression emerges from resource depletion or separate activity-dependent adaptation.

**User:** Yes start with suppression. most importantly I am leaning towards a model where both suppression and association are not transient but are accumulated and consolidated (synaptic tagging) in a normalized/regularized way which would remove the separate parameters and decay rates. Evidence for and against?

**Assistant (condensed):** Short-term depression is distinct from persistent LTD; LTP and LTD support bidirectional consolidated learning. Cross-tagging experiments (Sajikumar and Frey, 2004) suggest opposite changes can share consolidation resources. Counterarguments: biological tags expire, short-term depression has independent mechanisms, and LTP/LTD induction differ. Replace separate association and suppression states with signed tags z in [-1,1] and weights in [0,1]:

```math
\dot w_i=\frac{\eta R}{1+\sum_j|z_j|}([z_i]_+(1-w_i)-[-z_i]_+w_i)
```

Consider consumption, displacement and contradictory stimulation instead of passive tag decay. Unconsumed stale tags are a possible risk. Separate reversible resource-mediated adaptation from pending bidirectional evidence and persistent modifications. Next determine tag direction.

**User (selecting the above equation):** Short answer, I am having trouble understanding this part of the equation, what does it mean? How should I read it

**Assistant (condensed):** `[z]_+ = max(0,z)`. Eta R is the resource-regulated rate; reciprocal denominator is competition; the bracket gives signed bounded modification. Positive tags strengthen toward one, negative tags weaken toward zero, and zero tags do nothing. Remaining capacity factors slow learning near boundaries.

## 7. Oscillatory temporal identity

**User:** I would posit that an a short-term adaptive inhibition/excitation factor should impact the efficiency of synaptic propagation which I think we already capture with R leading to decreased rates of activation for back-to-back spiking with no rest in between (or does our model not capture this?) but beyond that I would propose that positive and negative associations/tags might be derived from some preferred/configured rhythm or "heartbeat" of the cell and this is where differentiation between cells in a population might be able to be introduced: each cell would have an inherent timing or circadian rhythm based on some simple sinusoidal parameters (frequency/phase/shift) such that a cell may be more or less dipolar (+/-) based on these parameters. This does add a set of parameters but I would argue we could eliminate many of the existing parameters and this gives a natural oscillatory attractor for cell learning. Thoughts? Evidence?

**Assistant (condensed):** Earlier resource modulation affected plasticity but not activation explicitly. Add `y=f_activation(R sum_i w_i x_i)` to approximate reversible fatigue. Phase-dependent plasticity (e.g., Huerta and Lisman, 1995), intrinsic resonance, and network entrainment motivate oscillatory learning preference, but phase is not universally sufficient to determine plasticity direction. Normalize a fixed sinusoid:

```math
p(t)=\frac{\sin(2\pi ft+\phi)+b}{1+|b|}
```
```math
\dot z_i=\eta Rx_i(p(t)-z_i)
```

Frequency, phase and bias control temporal identity; bias changes relative preference for positive and negative learning. Tags move toward a bounded phase-dependent target. Without consumption, inactive tags persist. A prescribed sinusoid is a temporal preference, not yet an entrainable dynamical attractor. Investigate configured differentiation, then later adaptive phase if warranted.

**User:** Yes this sounds good, initial configuration of these parameters is the plan with populations with randomly initialized (but bounded) parameters as a later study

**Assistant (condensed):** Stage experiments: single-neuron configured parameters; controlled heterogeneous population; bounded random initialization. Keep frequency, phase and bias fixed initially. Next resolve tag consumption.

## 8. Tag consumption and temporal magnitude

**User:** I thought this was the competitive normalization idea during consolidation? Or do you mean temporal preference of signed tags? Maybe i don’t understand

**Assistant (condensed):** These are distinct. Temporal preference generates signed tags; competition allocates capacity; consumption determines what happens to evidence afterward. Without consumption, a single tag could keep strengthening a weight indefinitely. Choose whether tags represent persistent learned preferences or pending weight modifications.

**User:** Pending weight modification, tags are consumed with consolidation. Also want to double check our temporal preference modifies tag influence/proportionality as well as sign

**Assistant (condensed):** Yes. The sinusoid determines both sign and magnitude of the tag target; a zero preference moves stimulated tags toward zero rather than merely stopping learning. Initially propose `dz/dt=eta R x_i(p-z_i)-dw_i/dt`. Limitation: tags may remain when weights saturate. This is later resolved by charging/consuming allocated capacity.

## 9. Remaining parameters and final decisions

**User:** Great, with this in mind what parameter groups might we be able to drop?

**Assistant (condensed):** Drop independent association/suppression/consolidation rates, passive tag decay rates, short-term adaptation rate, separate learning thresholds, fixed consolidation window as a biological parameter, and explicit saturation parameters. Seven remaining parameters at that stage: eta, rho, c_a, c_w, f, phi, b. Investigate activation threshold, long-term passive decay, resource recovery and tags at saturation.

**User:** Here are my thoughts:
Activation - yes, the threshold should be some constant value derived from the the total magnitude of feature weight so it scales with the number of features and the range of weight values associated with each feature. e.g. with 100 weights with a possible value of 1.0 with a desired sparsity of 10% the threshold could be something like 10. a simple calculation. Investigation would be required on the ideal sparsity to maximize information gain but I imagine a single sparsity parameter would be required anyway. 
Long-term weight decay - contradictory learning should be our preferred regulatory mechanism. 
Resource recover - I would keep this for now
Tag saturation - all evidence should be consumed regardless of whether it can be incorporated

**Assistant (condensed):** Use `theta=s sum_i w_i^max`; activate when `R sum_i w_i x_i >= theta`. A threshold fraction of .1 does not guarantee .1 firing sparsity. No passive weight decay. Retain deficit-proportional recovery. Separate allocated capacity from realized weight update:

```math
q_i=\frac{\eta Rz_i}{1+\sum_j|z_j|}
```
```math
\dot w_i=[q_i]_+(1-w_i)-[-q_i]_+w_i
```
```math
\dot z_i=\eta Rx_i(p-z_i)-q_i
```

Eight parameters and 2N+1 persistent state variables. Recommend charging for allocation even when evidence does not change the weight.

**User:** I agree on allocated capacity based consumption

**Assistant (condensed):** Resource regulation becomes `dR/dt=rho(1-R)-c_a y-c_w sum_i |q_i|`. Allocation is bounded by eta R, independent of synapse count. Evidence costs resources regardless of weight saturation; no additional parameters. Next formalize integration and validation.

## 10. Numerical stability and execution modes

**User:** Great. I prefer updates in discrete windows of time for computational reasons but continuous integration/updates over time should be supported for the base model. Numerical stability is very important in my mind and that mostly comes down to bounding parameters and state values. What do you suggest?

**Assistant (condensed):** Treat continuous equations as reference, with discrete and windowed execution as integration strategies. State bounds: x,w,R in [0,1], z,p in [-1,1], y binary. Eta and costs nonnegative; rho and f positive; phase in [0,2pi); bias [-1,1]; threshold fraction (0,1]. Upper rate bounds depend on practical integration/accuracy ranges. Use the temporal preference, activation, allocation, weight and tag equations agreed above. Propose resource equation modification:

```math
\dot R=\rho(1-R)-c_aRy-c_w\sum_i|q_i|
```

The R multiplier makes activation cost vanish at resource depletion, but changes the previous fixed-cost assumption. Freeze affine coefficients over a timestep and use exponential integration:

```math
u_{t+\Delta t}=u_t+(1-e^{-k\Delta t})(u^*-u_t)
```

This preserves bounds if the target is inside the bounds; it is exact only for frozen coefficients. Support reference integration, simultaneous per-step integration, and windowed weight commits. Preserve phase-weighted and resource-weighted evidence. Window size is an execution setting. Test boundedness, convergence, window consistency, quiescent stability, extreme conditions and temporal resolution. Bound preservation is distinct from accuracy and dynamical stability.

## 11. Documentation request

**User:** excellent, please summarize this conversation and where we landed in the following .md docs: approach.md (our initial approach and model development process, background, etc.), model-dynamics.md (the new model with parameter/bounds, descriptions, and all necessary information) and dev-log.md (the transcript of our conversation). Once you have done that please distill the important points of where we landed into context an agent can use to implement this

**Outcome:** The accompanying documents capture the final model, mathematical integration details and coding-agent handoff. The specification makes additional implementation choices explicit: frozen-coefficient targets, threshold-crossing caveats, and a shadow-weight baseline for windowed commits. No simulation has been run in this documentation task.

## Implementation handoff [#handoff]

The brief given to the implementing agent, kept as written. How it was carried out: [implementation notes](/archive/models/v1#implementation).

Implement a minimal, deterministic single-neuron simulator using the [specification](/archive/models/v1) as the normative specification and the [approach](/archive/models/v1/approach) for rationale. Keep the neuron model independent from solver, experiment runner and visualization. No additional biological parameters without explicit justification.

### Requirements

- Eight intrinsic parameters: eta, rho, c_a, c_w, f, phi, b, s. Store w[N], z[N], R; all normalized. Use vectorized operations where appropriate, float64 initially. No mandated programming language or framework; use the existing project stack.
- Expose pure functions for temporal preference, activation, competitive allocation, continuous RHS, and bounded exponential step. Validate shape, finite values and domains; all substep derivatives read the old snapshot.
- Use signed tags as pending evidence. Phase controls sign and magnitude; tags move toward preference under input and are consumed by consolidation even when weights cannot change. No independent decay, tag saturation threshold, suppression state or consolidation rate.
- Charge resource cost for total absolute allocated capacity, not realized weight change. Use R-proportional activation drain in the reference (explicit modeling convention).
- Implement discrete integration and a reference integration path. Support windowed weight commits using shadow weights as the baseline proposal; one-step windows must match ordinary discrete mode. Preserve the temporal order of positive/negative updates. Do not average unweighted inputs or reset tags at a window boundary.
- Keep timestep/window size, initialization, duration, input schedules and random seeds external to intrinsic parameters. Log committed weights, tags, resources, activation, preference and allocation; distinguish shadow state if exposed.
- Use stable exponential coefficient `-expm1(-rate*h)`, handle zero rate explicitly. Derive the resource target using the proportional drain coefficient, not frozen absolute expenditure. Validate numerical invariants; do not hide errors with clipping.

### Deliverables / acceptance

1. State/config definitions, validated reference RHS and exponential step.
2. Simulation interfaces for discrete, reference and windowed execution; deterministic input schedules.
3. Unit tests for analytic frozen updates, bounds, zero-rate handling, saturation consumption, competition, phase signs, activation threshold and resource accounting.
4. Experiments for quiescence, sustained input and rest, phase-aligned pulses, competing inputs, contradictory learning, timestep refinement and window-size comparison. Record runtime and error, not just plots.
5. Short README explaining parameters, execution options and how to run tests/experiments. Document assumptions and any deviations.

### Explicit non-goals

No network entrainment, adaptive frequency/phase, dendritic compartments, separate protein pools, automatic sparsity control, passive forgetting or arbitrary additional learning constants. Population experiments come later: configured heterogeneity first, bounded random initialization second.

### Open issues to report rather than silently fix

Hard threshold may chatter in continuous time; define sampling/event conventions and compare refinement. Windowed commits alter feedback and may not actually accelerate execution. Input-only tagging has no explicit postsynaptic coincidence gate. Threshold fraction is not measured sparsity. Rate ranges, initialization defaults, reference solver, and information-gain metric have not been fixed. The shadow-weight algorithm and exact frozen-coefficient formulas are implementation clarifications developed in this export, not pre-existing empirical findings.

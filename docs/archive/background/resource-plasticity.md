---
title: Resource-Mediated Plasticity
description: "The minimal regulatory unit and its three plasticity processes."
---

# Resource-mediated plasticity

> **Archived.** The current model is described under [Models](/models).

> This page describes the concept behind [model v0](/archive/models/v0). [Model v1](/archive/models/v1) replaces
> suppression and association with signed tags and competitive consolidation;
> [model v2](/archive/models/v2) uses resources to regulate activity, not to pay for learning.
> [Model v3](/archive/models/v3) adds per-synapse resources for habituation and learns toward a
> rhythmic drive target.

## Motivation

A recurring modeling difficulty is balancing short-term adaptation, persistent memory, resource consumption and learning rates. A single learning rate conflates processes that may respond differently to internal conditions.

Synaptic tagging and capture provides biological inspiration: transient synaptic tags can interact with plasticity-related products to stabilize changes. The proposed model abstracts this distinction into transient association and persistent consolidation. Its resource equations are hypotheses, not direct derivations from biological studies.

## Minimal unit

Assume nonnegative inputs x_i, bounded activation y, a normalized shared resource pool R, and per-input suppression h_i, transient association z_i and persistent weight w_i.

```text
dR/dt   = rho (1-R) - R (c_a y + c_p C)
dh_i/dt = eta_h (1-R) x_i - lambda_h h_i
dz_i/dt = eta_z R x_i y - lambda_z z_i
dw_i/dt = eta_w R^p z_i - lambda_w w_i
w_eff_i = (w_i + z_i) exp(-h_i)
tau_y dy/dt = -y + f(sum_i(w_eff_i x_i) - theta)
```

Here f is a bounded nonnegative activation function, theta is a threshold, rho is the recovery rate, C is the aggregate plasticity-update magnitude, and p defaults to 2. The eta parameters set maximum plasticity rates; lambda parameters set decay rates. Persistent weights should decay more slowly than transient associations. Start with small positive persistent weights that permit initial activation.

The current convention is the per-synapse mean, C = mean_i(|dh_i/dt| + |dz_i/dt| + |dw_i/dt|), so plasticity cost does not scale with input count. This charges passive decay as well as active plasticity and should be compared with active-update-only costs. Track actual integrated consumption separately from resource availability.

## Three regulatory processes

![Model v0 feedback: stimulation drives activation and resource depletion; depletion increases suppression, which inhibits activation, and reduces plasticity, which reduces depletion](/_assets/diagrams/feedback-loop.svg "inline")

| Process | Effective learning rate | Purpose |
|---|---|---|
| Suppression | eta_h (1-R) | Temporarily reduce stimulation under overload |
| Association | eta_z R | Encode correlated input and response |
| Consolidation | eta_w R^p | Stabilize selected transient associations |

The asymmetry is intentional: depletion accelerates suppression while reducing constructive plasticity. Suppression modulates effective weights rather than erasing persistent memory.

## Emergent regimes

- Rest: recovery and suppression decay.
- Sustainable stimulation: transient association.
- Repeated stimulation with sufficient resources: consolidation.
- Overload: depletion and accelerated suppression.
- Recovery: restoration of responsiveness and possible consolidation from residual tags.

No explicit mode-switching logic is required. These behaviors must be measured, not assumed.

## Open design questions

The shared pool gives indirect competition but does not explicitly select informative inputs. Hebbian updates may saturate activation or produce excessive weights; suppression depends on input magnitude rather than informational value. The basic model does not actively compensate for chronic understimulation or implement refractory dynamics. Consolidation does not consume tags directly. The resource pool combines distinct biological resources for simplicity, and its consumption vanishes at R=0 even if activation persists; this is a limitation of the abstraction, not a realistic metabolic claim.

Candidate extensions include normalization, BCM-like thresholds, novelty or prediction-error signals, explicit resource allocation and distinct metabolic/consolidation pools. Refractory-state-dependent suppression could use stimulation during limited response capacity as an overload signal. Test each extension separately after characterizing the initial model.

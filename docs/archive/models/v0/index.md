---
title: Model v0
folder_title: v0 · Transient suppression
description: "Superseded. Transient suppression and association, resource-gated consolidation, Euler integration."
status: deprecated
model: v0
---

# Model v0: transient suppression and association

> **Archived.** The current model is described under [Models](/models).

A rate neuron with one shared, finite resource pool. Learning rates are gated by
the resource level rather than scheduled. Frozen record; [model v1](/archive/models/v1) replaces it.

| Record | Value |
|---|---|
| Status | Superseded by [v1](/archive/models/v1) on 2026-12-04 |
| Code | Git tag [`model-v0`](https://github.com/kotulc/model-arlu/tree/model-v0) (`arlu/`, `configs/default.json`) |
| Studies | [Initial characterization](/archive/studies/initial-characterization) |
| Concept | [Resource-mediated plasticity](/archive/background/resource-plasticity) |
| Replaced because | Unbounded weight growth, suppression runaway above `cₚ ≈ 0.3`, 14 parameters |

Run it again with `git checkout model-v0`, then `python -m arlu.experiments`.

## Equations [#equations]

```text
dR/dt   = ρ(1 − R) − R(cₐ y + cₚ C)          C = meanᵢ(|dhᵢ/dt| + |dzᵢ/dt| + |dwᵢ/dt|)
dhᵢ/dt  = ηₕ (1 − R) xᵢ − λₕ hᵢ               suppression, grows when depleted
dzᵢ/dt  = η_z R xᵢ y − λ_z zᵢ                 association, grows when resourced
dwᵢ/dt  = η_w Rᵖ zᵢ − λ_w wᵢ                  consolidation, most resource-sensitive
w_effᵢ  = (wᵢ + zᵢ) exp(−hᵢ)
τ_y dy/dt = −y + tanh(g · max(Σᵢ w_effᵢ xᵢ − θ, 0))
```

## Defaults [#defaults]

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| ρ | 0.05 | ηₕ, λₕ | 1.0, 0.02 |
| cₐ | 0.5 | η_z, λ_z | 0.005, 0.1 |
| cₚ | 0.1 | η_w, λ_w, p | 0.05, 1e-4, 2 |
| τ_y, θ, g | 0.1, 0.1, 1.0 | w₀ | 0.01 |

Time is in seconds; the dashboard integrates with forward Euler at `dt = 0.01 s`.

## Assumptions [#assumptions]

- Inputs are nonnegative pixels in `[0, 1]`; all synapses are excitatory.
- `θ` is a fixed parameter; no threshold adaptation yet.
- `C` averages over synapses, so plasticity cost does not depend on input count.
- Drive `Σᵢ w_effᵢ xᵢ` is still a sum, so the effective `θ` does depend on input count.
- Decay terms count toward `C`, so forgetting also costs resources.

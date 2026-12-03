---
title: Model
description: Equations, defaults, and assumptions of the single-neuron ARLU prototype.
---

# Model

A rate neuron with one shared, finite resource pool. Learning rates are gated by
the resource level rather than scheduled.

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

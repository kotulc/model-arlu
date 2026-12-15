---
title: Model v2
folder_title: v2 · Homeostatic windows
description: "Pinned. Tags collect rhythm and firing-against-target evidence during stimulus; resources set the bias and, once per window, the size of the weight update."
status: experimental
model: v2
---

# Model v2: homeostatic windowed consolidation

> **Archived.** The current model is described under [Models](/models).

![Model v2 structure: input, the resource-biased rhythm, and firing against the target drive signed tags; at each window end the budget |R̄ − 0.5| is shared among tags and written to signed weights; unused inputs decay; weights drive activation; activation drains resources](/_assets/diagrams/v2-model.svg "inline")

One neuron with N synapses. Resources `R` track short-term activity: firing drains them at a
fixed rate. Two signals set learning: per step, each active input collects the rhythm (biased
by `R`) and the cell's firing against its target; per window, the distance of mean `R` from
0.5 sets how much the weights change. Inputs left unused while a stimulus is present slowly
decay. Learning has no resource cost. Six intrinsic parameters.

| Record | Value |
|---|---|
| Status | Pinned at model-v2 |
| Code | `arlu/model.py` (`MODEL = "v2"`), `configs/default.json`; browser port `site/components/arlu.js` |
| Replaces | [v1](/archive/models/v1): 8 parameters → 6; resource-costed, rate-based consolidation → windowed homeostasis |
| Rationale | [Approach](/archive/models/v2/approach), [Design log](/archive/models/v2/design-log) |
| Studies | [Baseline](/archive/studies/v2-baseline) |

## Principles [#principles]

| Principle | In this model |
|---|---|
| Minimal | Each mechanism is parameter-free or has one intrinsic parameter |
| Random intrinsics | `ρ`, `cₐ`, `f`, `φ`, `W`, `λ` (and initial weights, connectivity) can be drawn per cell |
| Everything else derived | Threshold, bias, target duty, budget, and competition follow from the state |
| Two timescales | Per step: which inputs, which way. Per window: how much |
| Stimulus time only | Tags, the window mean `R̄`, firing fractions, and decay count only steps with a stimulus |

## State and parameters [#state]

| State | Range | Meaning |
|---|---|---|
| `wᵢ` | [−1, 1] | Net weight: balance of excitatory (+) and inhibitory (−) synapses at input `i` |
| `mᵢ` | `{0, 1}` | Connectivity mask, fixed per cell |
| `R` | [0, 1] | Resource: short-term activity headroom |
| `zᵢ` | unbounded | Tag: signed evidence summed over the open window |
| `R̄` | [0, 1] | Mean `R` over the window's stimulus time |
| `xᵢ` | [0, 1] | Input, external |
| `y` | `{0, 1}` | Activation, derived each instant |

| Parameter | Domain | Default | Meaning |
|---|---|---|---|
| `ρ` rho | > 0 | 0.05 | Resource recovery rate (1/s) |
| `cₐ` c_a | ≥ 0 | 0.1 | Resource drain while firing (1/s) |
| `f` | > 0 | 0.1 | Rhythm frequency (Hz) |
| `φ` phi | [0, 2π) | 0 | Rhythm phase (rad) |
| `W` | > 0 | 5 | Learning window (s); also sets learning speed |
| `λ` lam | ≥ 0 | 0.002 | Decay of inputs unused during stimulus (1/s) |

| Constant or derived | Value | Why |
|---|---|---|
| Threshold | 1 | Unit of drive: two inputs are needed to fire |
| Target `R*` | 0.5 | Midpoint: equally far from exhaustion and rest |
| Target duty `y*` | `ρ/(2cₐ)` = 0.25 | The firing fraction at which mean `Ṙ = 0` when `R = 0.5` |

Execution settings: timestep `h = 0.01 s`, initial weights `w₀ = 0.5` (or random), connection
density 1, `R = 1`.

## Equations [#equations]

![Range of the preference p against resources: phase decides the sign near R = 0.5; above 0.73 all phases are positive, below 0.27 all negative](/_assets/diagrams/bias.svg "inline")

Continuously:

```math
y=\mathbf{1}\Big[R\sum_i m_iw_ix_i>1\Big],\qquad \dot R=\rho(1-R)-c_a\,y
```

```math
b=\ln\frac{R}{1-R},\qquad p=\frac{\sin(2\pi ft+\phi)+b}{1+|b|},\qquad y^*=\frac{\rho}{2c_a}
```

While a stimulus is present (any `mᵢxᵢ > 0`):

```math
\dot z_i=m_ix_i\,(p+y^*-y),\qquad \dot w_i=-\lambda\,w_i|w_i|\ \text{ if } m_i=1,\ x_i=0,
\qquad \dot S=R,\qquad \dot T=1
```

At the end of each window of length `W`, then reset `z, S, T` to 0:

```math
E=\frac{S}{T}-\tfrac12,\qquad q_i=|E|\,\frac{z_i}{1+\sum_j|z_j|},\qquad
w_i\leftarrow w_i+[q_i]_+(1-w_i)-[-q_i]_+(1+w_i)
```

| Term | Reading |
|---|---|
| `y` | Fires when resource-scaled drive exceeds 1; a tired cell stops firing once `R < 1/Σwx` |
| `Ṙ` | Recovers toward 1; drains at a fixed rate `cₐ` while firing, so sustained firing empties `R` until the cell can no longer fire |
| `b` | Log-odds of `R`: 0 at equilibrium, positive when rested, negative when depleted |
| `p` | The rhythm shifted by `b`. Near `R = 0.5` phase decides the sign; far from it `R` alone does |
| `y* − y` | Firing against the target duty: active inputs lose while the cell fires, gain while it is silent |
| `zᵢ` | Input × (preference + firing error), summed over stimulus time only |
| `ẇᵢ` (decay) | Connected inputs absent while a stimulus is present shrink toward 0; nothing decays at rest |
| `E` | Window error: mean `R` during stimulus minus 0.5. Sets the size, never the sign |
| `qᵢ` | Each tag's share of the budget `\|E\|`; shares add to less than 1 |
| `wᵢ` | Moves a fraction `\|qᵢ\|` toward +1 or −1 |

## Properties [#properties]

| Property | Statement |
|---|---|
| Bounds | `R ∈ [0, 1]` (exact step, clamped at 0); `w ∈ [−1, 1]` (convex update, `\|q\| < 0.5`; decay never crosses 0) |
| Equilibrium | Learning stops at `R̄ = 0.5`; under steady input the cell then fires `y* = ρ/(2cₐ)` of stimulus time |
| No stimulus, no learning | Tags, `R̄`, and decay act only during stimulus; empty windows change nothing |
| Depletion | Sustained firing drains `R` to `1/Σwx` (0.02 for the whole field at `w = 0.5`), where firing stops |
| Learning speed | At most `\|E\| ≤ 0.5` of change per window, split among tags: the rate is `\|E\|/W` |
| Over-activity | Low `R` makes `b < 0` and `y > y*`: active inputs tag negative and are pruned |
| Under-activity | High `R` makes `b > 0` and `y < y*`: active inputs tag positive and grow |
| Phase | Through `p` alone, matters only for `0.27 < R < 0.73`; the firing term extends it to rested cells that fire |
| Brief stimuli | Firing within a short stimulus is all-or-nothing, so its `R̄` is set by `cₐ`, duration, and recovery, not by the weights |

## Numerical method [#numerics]

| Variable | Update per step `h` |
|---|---|
| `R` | Exact exponential step toward `1 − cₐy/ρ` with `y` frozen, clamped at 0 |
| `zᵢ`, `S`, `T` | Euler sums with `p`, `y`, `R` from the start of the step |
| `wᵢ` (decay) | Exact step `w/(1 + λh\|w\|)` |
| `wᵢ` (window) | Once per window, the convex update above |

Windows are aligned to absolute time (`t` a multiple of `W`). `simulate.reference` integrates
`R`, `w`, `z`, `S`, `T` with RK45 between input changes and window ends, then consolidates
identically. Under steady input the equilibrium sits on the threshold, where `y` toggles every
few steps; the firing fraction is then a duty cycle.

## Open questions [#open]

| Topic | Status |
|---|---|
| Brief stimuli | No `cₐ` lets 2 s flashes reach `R̄ = 0.5`: they flip from under- to over-active between `cₐ` = 0.1 and 0.15 while firing through every flash |
| Learning speed | `\|E\|` per window split across tags; integrating `E` across windows is 2–10× faster but overshoots |
| Partly used inputs | Decay also shrinks inputs active only part of the time (a moving dot's pixels) |
| Phase at rest | While firing, `y* − y < 0` offsets a rested cell's positive bias, so phase still signs tags; a rested, silent cell tags every input positive |
| Short-term suppression | `R²` in the drive suppresses faster but slows learning; not adopted |

## Validation [#validation]

`python -m arlu.checks` runs the property checks; `python -m arlu.experiments` runs the
experiments (`--set W=50` overrides a parameter). Both save JSON records with `--save NAME`.

| Check | Claim |
|---|---|
| `bounds` | Random parameters, weights, masks, inputs, sizes (N ≤ 2000), steps (h ≤ 1) stay in bounds |
| `quiescence` | No stimulus: tags stay 0, windows change nothing, `R` recovers |
| `preference` | `b(0.5) = 0`; `p` spans [−1, 1] at 0.5, is one-sided at 0.8 / 0.2, `±1` at 1 / 0 |
| `stimulus_only` | Tags and `R̄` accumulate only on steps with a stimulus |
| `equilibrium` | At `R̄ = 0.5` nothing changes, whatever the tags |
| `sign` | The tag sets the direction; over- and under-activity move a tagged weight the same way |
| `budget` | Total change `< \|E\| ≤ 0.5`, growing with distance from 0.5 |
| `competition` | One tag's share falls as other tags grow |
| `threshold` | One maximal synapse never fires; two fire only when `R > 0.5` |
| `mask` | Unconnected synapses never drive activation or collect tags |
| `resources` | The `R` step matches the exact solution with `y` held fixed |

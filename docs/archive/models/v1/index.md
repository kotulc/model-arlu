---
title: Model v1
folder_title: v1 · Signed tags
description: "Superseded. Signed tags, competitive consolidation, temporal preference, bound-preserving exponential steps."
status: deprecated
model: v1
---

# Model v1: signed tags and competitive consolidation

> **Archived.** The current model is described under [Models](/models).

![Model v1 structure: input and temporal preference drive signed tags; resources gate tags and competitive consolidation, which writes persistent weights; weights drive activation; activation and consolidation drain resources](/_assets/diagrams/v1-model.svg "inline")

One neuron with N synapses. Each synapse holds a persistent weight and a signed tag of
pending evidence; the neuron holds one shared resource. Eight intrinsic parameters. The
continuous equations below are the reference; the code steps them with a bound-preserving
exponential update. Frozen record; [model v2](/archive/models/v2) replaces it.

| Record | Value |
|---|---|
| Status | Superseded by [v2](/archive/models/v2) on 2026-12-04 |
| Code | Git tag [`model-v1`](https://github.com/kotulc/model-arlu/tree/model-v1) (`arlu/`, `configs/default.json`, `site/components/arlu.js`) |
| Replaces | [v0](/archive/models/v0): no suppression state, no decay terms, 14 → 8 parameters |
| Rationale | [Approach](/archive/models/v1/approach), [Design log](/archive/models/v1/design-log) |
| Studies | [Baseline characterization](/archive/studies/v1-baseline) |
| Replaced because | Too many tuned parameters (8); fixed `sN` threshold unreachable by small stimuli; resources charged for learning rather than regulating activity |

Run it again with `git checkout model-v1`, then `python -m arlu.checks` and
`python -m arlu.experiments`.

## State and parameters [#state]

| State | Range | Meaning |
|---|---|---|
| `wᵢ` | [0, 1] | Persistent weight |
| `zᵢ` | [−1, 1] | Signed tag: pending evidence for a weight change |
| `R` | [0, 1] | Shared resource (abstract metabolic headroom) |
| `xᵢ` | [0, 1] | Input, external |
| `y` | `{0, 1}` | Activation, derived each instant |

| Parameter | Domain | Default | Meaning |
|---|---|---|---|
| `η` eta | ≥ 0 | 0.5 | Shared plasticity rate (1/s) |
| `ρ` rho | > 0 | 0.05 | Resource recovery rate (1/s) |
| `cₐ` c_a | ≥ 0 | 0.2 | Activation drain rate (1/s) |
| `c_w` c_w | ≥ 0 | 0.1 | Resource cost per allocated tag unit |
| `f` | > 0 | 0.1 | Preference frequency (Hz) |
| `φ` phi | [0, 2π) | 0 | Preference phase (rad) |
| `b` | [−1, 1] | 0 | Preference bias |
| `s` | (0, 1] | 0.1 | Threshold fraction |

No defaults were agreed in the design discussion. These are provisional working values:
a 10 s preference period to match the 10 s stimulus period, recovery over ~20 s, and
consolidation cost comparable to recovery (`c_w η = ρ`). Execution settings are separate:
timestep `h = 0.01 s`, initial weights `w₀ = 0.5`, `z = 0`, `R = 1`.

## Equations [#equations]

![Temporal preference over one period: positive half-cycle drives tags positive, negative half-cycle negative; flashes at each peak move weights in opposite directions](/_assets/diagrams/preference.svg "inline")

With $[a]_+ = \max(a, 0)$:

```math
p(t)=\frac{\sin(2\pi ft+\phi)+b}{1+|b|}
```

```math
\theta=sN,\qquad y=\mathbf{1}\Big[R\sum_i w_ix_i\ge\theta\Big]
```

```math
D=1+\sum_j|z_j|,\qquad k=\frac{\eta R}{D},\qquad q_i=kz_i
```

```math
\dot w_i=[q_i]_+(1-w_i)-[-q_i]_+\,w_i
```

```math
\dot z_i=\eta Rx_i\,(p-z_i)-q_i
```

```math
\dot R=\rho(1-R)-c_aRy-c_w\sum_i|q_i|
```

| Term | Reading |
|---|---|
| `p(t)` | Temporal preference: sign and size of the evidence a stimulated synapse collects now |
| `θ = sN` | Fixed threshold: a fraction of the largest possible drive; not a firing sparsity |
| `q = kz` | Allocated capacity; total `Q = Σ\|qᵢ\| = ηR(D−1)/D ≤ ηR`, shared by all tags |
| `ẇ` | Positive allocation strengthens toward 1, negative weakens toward 0 |
| `ż` | Input pulls the tag toward `p`; allocation consumes it, even at a saturated weight |
| `Ṙ` | Recovery, minus activation drain and the cost of allocated (not realized) change |

No passive decay of tags or weights; contradictory evidence is the only way to forget.
Without input, tags are consumed asymptotically and weights settle.

## Numerical method [#numerics]

The box `w, R ∈ [0, 1]`, `z ∈ [−1, 1]` is invariant: at each boundary the vector field points
inward. Each step of length `h` reads one immutable snapshot (`p(t)`, `x(t)`, `y`, `D`, `k`, `q`)
and moves every variable part of the way to a frozen target, a convex combination that stays
in bounds:

```math
u_{t+h}=u_t+E(a,h)\,(T-u_t),\qquad E(a,h)=-\operatorname{expm1}(-ah)
```

| Variable | Rate `a` | Target `T` |
|---|---|---|
| `wᵢ` | `\|qᵢ\|` | 1 if `qᵢ > 0`, 0 if `qᵢ < 0` |
| `zᵢ` | `Aᵢ + k`, with `Aᵢ = ηRxᵢ` | `Aᵢ p / (Aᵢ + k)` |
| `R` | `ρ + cₐy + c_w η L`, with `L = (D−1)/D` | `ρ / a` |

A zero rate leaves the variable unchanged. This is first-order exponential Euler: exact for
each frozen affine equation, not for the coupled system. Bound preservation is not accuracy;
convergence is checked by refining `h`.

## Execution modes [#modes]

| Mode | Code | Behavior |
|---|---|---|
| Discrete | `simulate.run(P, X, h)` | One exponential step per `h`; `y` from the start-of-step snapshot (`≥` convention) |
| Windowed | `run(..., window=n)` | Activation reads weights committed every `n` steps; shadow weights step every `h`; partial final window flushed. `n = 1` equals discrete exactly |
| Reference | `simulate.reference(P, X, h)` | Adaptive RK45 on the continuous right-hand side, restarted at each input change; `y` inside the right-hand side |

Inputs are piecewise constant over each step. Timestep, window, initial state, input
schedule, and seeds are execution settings, not model parameters.

## Implementation notes [#implementation]

Decisions made while implementing the [handoff](/archive/models/v1/design-log), and open issues to
report rather than silently fix:

| Topic | Decision or finding |
|---|---|
| Invalid states | `State.validate` raises; `run` reports `Unstable`. No clipping. |
| Threshold chatter | Under sustained input, `R` settles on the threshold and `y` toggles every few steps; switch counts double as `h` halves while states and on-time converge. [Study](/archive/studies/v1-baseline#numerics) |
| Reference solver | RK45 is fast away from the threshold and ~1000× slower in the chatter regime |
| Windowed commits | `w` affects only `y`, so windows matter only near the threshold; no speedup measured |
| Learning ignores `y` | Tags depend on input, phase, and `R`, not on firing; an explicit assumption to test |
| Fixed threshold | At `s = 0.1` (θ = 10) the 10×10 dot (≤ 4 px) can never fire; `s` is set per experiment |
| Competition dilution | Per-synapse consolidation falls ~1/(number of tagged synapses) |
| Defaults | Provisional; see [State and parameters](#state) |

## Validation [#validation]

`python -m arlu.checks` runs the property checks below; `python -m arlu.experiments` runs
the experiments. Both save JSON records with `--save NAME` (see
[Recording results](/guide#recording)).

| Check | Claim |
|---|---|
| `consistent` | Step converges to the right-hand side as `h → 0` |
| `bounds` | Random and extreme parameters, inputs, sizes (N ≤ 2000), and steps (h ≤ 10) stay in bounds |
| `zero_eta` | `η = 0`: tags and weights never change, no consolidation cost |
| `quiescence` | No input: tags → 0, `R` → 1, weights settle |
| `no_drift` | Zero tags and no input: weights and tags exactly unchanged |
| `saturation` | Saturated weights hold while their tags are consumed and charged |
| `competition` | `Q ≤ ηR`; one tag's allocation falls as other tags grow |
| `phase` | Opposite peaks give opposite weight changes; intermediate phase is smaller; `b = ±1` is one-sided |
| `threshold` | `θ = sN`; the same input fires at `R = 1` but not at `R = 0.5` |
| `resources` | `Ṙ` matches the accounting identity, `Σ\|q\| = ηRL` |
| `window_one` | One-step windows equal discrete stepping exactly |
| `order` | Error halves as `h` halves, away from the threshold |

---
title: Estimator Cell
description: "A local estimator with a small dendritic tree: K signed, rectified branches summed with a learned bias and bounded to the target range. Learns its dynamic target by normalized LMS through the active branches; fires on surprise, a z-score against the error spread calibrated while learning; learning gated from outside. Runs as a batched population layer with shared, grouped, or per-cell weights."
status: experimental
model: v3
---

# Estimator cell

The active [drive-tracking candidate](/models/candidates). A cell maps its input `x` (plus
noise) to a dynamic target `T`, outputs its estimate `z`, and fires when the error is
surprising. Populations of cells are stepped together as one layer.

| Code | Role |
|---|---|
| `arlu/layer.py` | `EstimatorLayer`: the cell as a batched torch population; the reference implementation |
| `arlu/bank.py` | `Bank`: several pools of the same shape in one layer, with per-pool traits |
| `arlu/routed.py` | `Routed`: a bank whose pools specialize by fair local competition; `Contest`: the competition alone |
| `arlu/stack.py` | `Stack`: layers in which each layer sets the targets of the one below |
| `arlu/estimator.py` | The single linear cell (K 1, unbounded) in numpy; the layer matches it to rounding |

## Cell [#cell]

The cell is a small dendritic tree: K branches each weigh the whole input, are rectified, and
are summed with fixed signs at the soma, together with a learned bias.

| Part | Form | Role |
|---|---|---|
| Branch drive | `u_k = w_k · x` | One weight vector per branch over the cell's input |
| Branch output | `relu(u_k)` | A branch contributes only while its drive is positive (active) |
| Branch sign | `s_k`: alternating +1, −1 (signed) or all +1 | Fixed; signed trees can push the estimate both ways |
| Soma | `b + Σ_k s_k relu(u_k)` | Sum of branch outputs and the learned bias (reads a constant input of 1) |
| Bound | tanh squash into the target range plus a margin | Keeps estimates in range; saturated cells keep learning |
| K 1 | `z = b + w · x` (no rectification) | The linear cell |

```math
u_k = w_k\cdot x,\qquad
\tilde z = b + \sum_k s_k\,\mathrm{relu}(u_k),\qquad
z = c + r\,\tanh\!\left(\frac{\tilde z - c}{r}\right)
```

`c` is the centre of the bound, `r` its half-width times (1 + margin). The slope of the squash is
ignored by learning: the error drives the update as for the unbounded cell.

## Error, surprise, and learning [#learning]

```math
e = T - z,\qquad y = \big[\,e^2 \ge \theta^2\,(v+\varepsilon)\,\big]
```

```math
\Delta w_k = h\,g\,e\,s_k\,o_k\,x,\qquad \Delta b = h\,g\,e,\qquad
g = \ell\,\frac{\eta}{\varepsilon+\max(q,\ p)},\qquad p = (\|x\|^2)\max(1, \textstyle\sum_k o_k) + 1
```

```math
o_k = \begin{cases} 1 & u_k > 0 \\ \lambda & u_k \le 0 \text{ and } s_k e > 0 \\ 0 & \text{otherwise} \end{cases}
```

```math
\Delta q = h\rho\,(p - q),\qquad
\Delta v = h\rho\,\ell\,(e^2 - v),\qquad
\Delta m = h\rho\,\ell\,(T - m),\qquad
\Delta s = h\rho\,\ell\,\big((T-m)^2 - s\big)
```

| Term | Role |
|---|---|
| `y` | Surprise: fires while the error is large in either direction, measured against the cell's own calibrated error spread |
| `ℓ` | Learning gate in [0, 1], set from outside per cell, per pool, or per batch item |
| `o_k` | Which branches learn: the active ones; with leak `λ`, inactive branches whose sign agrees with the error learn at that fraction, so a cell whose branches of one sign are all off can recover (estimates unchanged) |
| `p` | Input power times the number of learning branches: normalized LMS through the active branches |
| `q` | Slow average of `p`; weak inputs are scaled by the remembered power |
| `v` | Error spread, averaged only while learning; sets the surprise threshold |
| `m`, `s` | Target mean and spread while learning; `skill = 1 − Σv / Σs` (as R²) |

One step per call: estimates and surprise use the state before the step.

## Layouts and shared updates [#layouts]

| Layout | Weights | Typical use |
|---|---|---|
| Shared | One tree for every cell | Cells reading patches: a convolution |
| Grouped | One tree per group (`groups`, e.g. one per channel) | A multi-channel convolution; banks of pools |
| Per cell | Each cell its own tree | Locally connected on patches, or fully connected on one input (optionally masked) |

A shared or grouped update is the sum of its cells' gated updates divided by their gate mass
(at least 1): a mean over the cells that learn, so gating most cells off does not shrink the
step. With `pooling` "surprise", each cell's contribution is weighted by its graded surprise
`e² / (v + ε)`, so a few badly wrong cells (a small object in a large frame) are not diluted by
the many cells that predict noise correctly.

## State [#state]

| State | Shape | Start | Meaning |
|---|---|---|---|
| `w` | (sets, K, n) | normal, std `scale / √n` | Branch weights; sets = 1 (shared), groups, or cells |
| `b` | (sets,) | 0 | Learned bias |
| `q` | (P,) | 0 | Input-power average |
| `v` | (P,) | 0 | Error spread (while learning) |
| `m`, `s` | (P,) | 0 | Target mean and spread (while learning) |
| `sign` | (K,) | fixed | Branch signs |

## Parameters [#parameters]

| Parameter | Default | Per cell | Role |
|---|---|---|---|
| `n`, `P` | given | — | Input length per cell; number of cells |
| `k` (K) | 4 | — | Branches per cell; 1 is the linear cell |
| `signed` | true | — | Alternating branch signs, else all +1 |
| `shared`, `groups`, `mask` | shared | — | Weight layout (see [layouts](#layouts)); mask (P, n) for fully connected cells |
| `eta` (η) | 1.0 /s | yes | Learning rate |
| `h` | 0.1 s | yes | Time step: scales every update and average (η h = 0.1 per frame) |
| `rho` (ρ) | 0.05 /s | yes | Rate of `q`, `v`, `m`, `s` |
| `theta` (θ) | 2 | yes | Surprise threshold, in calibrated error spreads |
| `eps` (ε) | 0.01 | yes | Normalization regularizer; floor of the error spread |
| `leak` (λ) | 0.1 | yes | Learning fraction of inactive branches that agree with the error |
| `bound`, `margin` | [0, 1], 0.1 | — | Squash range and margin; `bound` None: unbounded |
| `pooling` | "mean" | — | Shared updates: mean, or weighted by surprise |
| `scale` | 0.5 (K 1: 0) | — | Initial weight scale; hidden K 1 layers need it above 0 |

Per-cell parameters are (P,) tensors, so cells or pools with different traits still step in
one call.

## Banks [#banks]

`Bank(n, P, M, groups)` holds M pools of P cells in one grouped layer: pool `m` is cells
`mP … (m+1)P − 1` with its own weight sets. All pools read the same inputs.

| Method | Use |
|---|---|
| `estimate(X, slots, within)` | Estimates of chosen pools (optionally of some cells) in one call |
| `step(X, T, learn)` | Every pool learns in one call; targets and gates per pool or shared |
| `vary(m, scale)` | Randomize pool m's traits: η, θ, h × exp(N(0, scale)), λ + N(0, scale / 6) |
| `clone(src, dst)` | Pool dst becomes a varied copy of src (weights and statistics): selection |

## Organizing pools [#organizing]

| Mechanism | Rule | Evidence |
|---|---|---|
| Fair competition (`Routed`) | At each cell the pool with the least recent error nearby predicts. The learner is chosen the same way, with each pool's error scaled by its lifetime share of wins | [Local specialization](/studies/local-pools), [minimal template](/studies/template) |
| Targets from above (`EstimatorLayer.wish`) | A cell's error asks its inputs to change by `e w / (‖w‖² + 1)`. A hidden cell's target is its estimate plus its readers' wishes, times the slope of its bound | [Depth](/studies/depth) |

Together they solve tasks neither solves alone ([combined study](/studies/combined)).

### Where a hidden cell's target comes from [#targets]

Every cell is the same estimator; a layer is many of them side by side. Only the source of the
target differs: the world for top cells, their readers for hidden cells. The target is not the
error; it is *what the cell said, plus the change its readers asked for*.

| Step | Example: cell A reads hidden cell B with weight 2 |
|---|---|
| B's output; A's estimate; A's target | 0.4; 0.8; 1.0 |
| A's error | 1.0 − 0.8 = +0.2 |
| A corrects its weights | As any cell |
| A asks B to change | Error × weight / (weight² + 1) = 0.2 × 2 / 5 = +0.08 |
| B's target | 0.4 + 0.08 = 0.48, slightly less after the slope of B's bound |
| B learns toward it | As any cell, and asks the cells below in turn |

A cell with several readers adds up their requests.

## Behavior [#behavior]

| Capability | Result |
|---|---|
| Next-frame prediction, linear dynamics (K 1) | R² 0.78, against a batch ridge ceiling of 0.79 ([benchmark](/studies/world-benchmark)) |
| Action-conditioned dynamics | 0.50 linear; 0.80–0.88 with K 4 shared; 0.93 with 16 branches ([layer](/studies/estimator-layer), [nonlinearity](/studies/nonlinear-surprise)) |
| Surprise, θ 2 | Novel speed AUC 0.98; false alarms 0.02 at σ 0.1 |
| Relearning a changed world | R² 0.15 → 0.73 within 2000 frames |
| Agents | Pools of cells form world model, value, and reward of an [agent](/models/candidates/agent) that learns four environments online |

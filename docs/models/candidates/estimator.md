---
title: Estimator Cell
description: "The simplest learning cell in the project: one weighted sum of its inputs plus a learned bias, bounded to the target range. It moves its estimate toward a target by normalized LMS, signals surprise when its error is large for its usual error, and learns only when its gate allows. Cells become networks through where their targets come from, how they compete, and when they are recruited."
status: experimental
model: v3
---

# Estimator cell

The active [drive-tracking candidate](/models/candidates). A cell maps its input `x` (plus
noise) to a target `T`, outputs its estimate `z`, and signals surprise when its error is unusually
large. Every cell is the same; networks differ only in what cells read and where their targets
come from ([below](#organizing)).

| Code | Role |
|---|---|
| `arlu/layer.py` | `EstimatorLayer`: many cells stepped together in torch; the reference implementation |
| `arlu/bank.py` | `Bank`: several pools of the same shape in one layer, with per-pool traits |
| `arlu/routed.py` | `Routed`: a bank whose pools specialize by fair local competition; `Contest`: the competition alone |
| `arlu/stack.py` | `Stack`: layers in which each layer sets the targets of the one below |
| `arlu/circuit.py` | `Crowd`: populations of small random [circuits](/models/candidates/circuits) of bounded cells |
| `arlu/estimator.py` | The single unbounded cell in numpy; the layer matches it to rounding |

## Cell [#cell]

```math
\tilde z = b + w\cdot x,\qquad
z = c + r\,\tanh\!\left(\frac{\tilde z - c}{r}\right)
```

| Part | Role |
|---|---|
| `w · x` | One weighted sum of everything the cell reads |
| `b` | Learned bias: the estimate without input |
| Bound | Squash into the target range plus a margin: `c` is the range's centre, `r` its half-width times (1 + margin). Keeps estimates in range and makes cells in a circuit nonlinear |

One cell is a linear unit: it can't solve XOR. Two can ([circuits](/studies/circuits)).

## Error, surprise, and learning [#learning]

```math
e = T - z,\qquad y = \big[\,e^2 \ge \theta^2\,(v+\varepsilon)\,\big]
```

```math
\Delta w = h\,g\,e\,x,\qquad \Delta b = h\,g\,e,\qquad
g = \ell\,\frac{\eta}{\varepsilon+\|x\|^2+1}
```

```math
\Delta v = h\rho\,\ell\,(e^2 - v),\qquad
\Delta m = h\rho\,\ell\,(T - m),\qquad
\Delta s = h\rho\,\ell\,\big((T-m)^2 - s\big)
```

| Term | Role |
|---|---|
| `y` | Surprise: fires while the error is large in either direction, measured against the cell's own usual error |
| `ℓ` | Learning gate in [0, 1], set from outside per cell, per pool, or per batch item |
| `‖x‖² + 1` | Input power: the step is the same size for strong and weak inputs (normalized LMS) |
| `v` | Usual squared error, averaged only while learning; sets the surprise threshold |
| `m`, `s` | Target mean and spread while learning; `skill = 1 − Σv / Σs` (as R²) |

Learning ignores the slope of the bound, so a saturated cell can still correct itself. One step per
call: estimates and surprise use the state before the step.

## Layouts and shared updates [#layouts]

| Layout | Weights | Typical use |
|---|---|---|
| Shared | One weight set for every cell | Cells reading patches: a convolution |
| Grouped | One weight set per group (`groups`, e.g. one per channel) | A multi-channel convolution; banks of pools |
| Per cell | Each cell its own weights | Locally connected on patches, or fully connected on one input (optionally masked) |

A shared or grouped update is the sum of its cells' gated updates divided by their gate mass
(at least 1): a mean over the cells that learn, so gating most cells off does not shrink the
step. With `pooling` "surprise", each cell's contribution is weighted by its graded surprise
`e² / (v + ε)`, so a few badly wrong cells (a small object in a large frame) are not diluted by
the many cells that predict noise correctly.

## State [#state]

| State | Shape | Start | Meaning |
|---|---|---|---|
| `w` | (sets, K, n) | normal, std `scale / √n` | Weights (K 1 for the cell above); sets = 1 (shared), groups, or cells |
| `b` | (sets,) | 0 | Learned bias |
| `v` | (P,) | 0 | Error spread (while learning) |
| `m`, `s` | (P,) | 0 | Target mean and spread (while learning) |
| `sign` | (K,) | fixed | Branch signs ([optional branches](#branches)) |

## Parameters [#parameters]

| Parameter | Default | Per cell | Role |
|---|---|---|---|
| `n`, `P` | given | — | Input length per cell; number of cells |
| `k` (K) | 4 | — | Branches per cell. The agent and circuits pass 1; the default stays 4 for older studies |
| `signed` | true | — | K > 1: alternating branch signs, else all +1 |
| `shared`, `groups`, `mask` | shared | — | Weight layout (see [layouts](#layouts)); mask (P, n) for fully connected cells |
| `eta` (η) | 1.0 /s | yes | Learning rate |
| `h` | 0.1 s | yes | Time step: scales every update and average (η h = 0.1 per frame) |
| `rho` (ρ) | 0.05 /s | yes | Rate of `v`, `m`, `s` |
| `theta` (θ) | 2 | yes | Surprise threshold, in calibrated error spreads |
| `eps` (ε) | 0.01 | yes | Normalization regularizer; floor of the error spread |
| `leak` (λ) | 0.1 | yes | K > 1: learning fraction of inactive branches that agree with the error |
| `bound`, `margin` | [0, 1], 0.1 | — | Squash range and margin; `bound` None: unbounded |
| `pooling` | "mean" | — | Shared updates: mean, or weighted by surprise |
| `scale` | 0.5 (K 1: 0) | — | Initial weight scale; hidden cells need it above 0, or they all stay the same |

Per-cell parameters are (P,) tensors, so cells or pools with different traits still step in
one call.

## Optional: branches [#branches]

Earlier versions gave each cell K rectified branches with fixed signs `s_k`, a small dendritic
tree. The layer still supports it (`k` > 1).

```math
u_k = w_k\cdot x,\qquad \tilde z = b + \sum_k s_k\,\mathrm{relu}(u_k),\qquad
\Delta w_k = h\,g\,e\,s_k\,o_k\,x
```

Active branches learn (`o_k` = 1); an inactive one learns at the fraction λ when its sign agrees
with the error; the input power is multiplied by the number of learning branches.

| With branches | Evidence |
|---|---|
| A single cell is nonlinear | Action R² 0.93 with 16 branches against 0.50 linear ([nonlinearity](/studies/nonlinear-surprise)) |
| No gain in the agent once pools compete | 4 → 1 branches: −0.01 to −0.02 ([ablation](/studies/ablation)) |
| Still useful without shared pools | Chase 0.90 with, 0.80 without ([ablation](/studies/ablation)) |

The nonlinearity now comes from cells working together rather than from inside one cell.

## Banks [#banks]

`Bank(n, P, M, groups)` holds M pools of P cells in one grouped layer: pool `m` is cells
`mP … (m+1)P − 1` with its own weight sets. All pools read the same inputs.

| Method | Use |
|---|---|
| `estimate(X, slots)` | Estimates of chosen pools in one call |
| `step(X, T, learn)` | Every pool learns in one call; targets and gates per pool or shared |
| `vary(m, scale)` | Randomize pool m's traits: η, θ, h × exp(N(0, scale)) |
| `clone(src, dst)` | Pool dst becomes a varied copy of src (weights and statistics): selection |

## Organizing pools [#organizing]

| Mechanism | Rule | Evidence |
|---|---|---|
| Fair competition (`Routed`) | At each cell the pool with the least recent error nearby predicts. The learner is chosen the same way, with each pool's error scaled by its lifetime share of wins | [Local specialization](/studies/local-pools), [minimal template](/studies/template) |
| Targets from above (`EstimatorLayer.wish`) | A cell's error asks its inputs to change by `e w / (‖w‖² + 1)`. A hidden cell's target is its estimate plus its readers' wishes, times the slope of its bound | [Depth](/studies/depth) |
| Broadcast feedback and recruitment | Without layers: cells learn from the outputs' error through fixed random weights, and wake only while the output stays wrong. Output errors below a tolerance count as none. Small circuits; not yet used in the agent | [Circuits](/studies/circuits) |
| Memory | Cells read the pool's last outputs and correct their last three lessons with each new error; after a wrong answer the pool reads the true one. Not yet used in the agent | [Memory circuits](/studies/circuit-memory) |
| Growing rule | One error signal shared by every cell; cells differ only by chance at birth, wake while answers are wrong, and sleep when not needed. Replaces the two rows above in the puzzles; not yet used in the agent | [Growing circuits](/studies/grow) |
| Overproduce and prune (current template) | Many small circuits with random traits learn side by side; the worst predictors are dropped or start anew. Not yet used in the agent | [Overproduce and prune](/studies/prune) |

Competition and targets from above together solve tasks neither solves alone ([combined study](/studies/combined)).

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
| Circuits | Pools of identical cells solve logic puzzles without layers ([circuits](/studies/circuits)) |
| Agents | Pools of cells form world model, value, and reward of an [agent](/models/candidates/agent) that learns four environments online |

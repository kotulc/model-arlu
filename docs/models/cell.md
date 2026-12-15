---
title: Cell
description: "The one cell everything is built from: a weighted sum plus a learned bias, bounded, learning toward a target and signalling surprise when its error is unusually large."
level: Cell
---

# Cell

The estimator cell maps its inputs `x` to a target `T`, outputs its estimate `z`, and signals
surprise when its error is unusually large. Every cell is the same. What it reads and who sets its target
is decided one level up, in the [circuit](/models/circuit).

| At a glance | |
|---|---|
| Computes | One weighted sum plus a bias, squashed into range |
| Learns | A step toward the target, the same size for strong and weak inputs |
| Signals | Its estimate, and surprise: "my error is large for me" |
| Can't do alone | XOR or anything else that isn't linear; remember |
| Set from outside | The target, and whether to learn now |

## Equations [#equations]

```math
\tilde z = b + w\cdot x,\qquad
z = c + r\,\tanh\!\left(\frac{\tilde z - c}{r}\right)
```

| Part | Role |
|---|---|
| `w · x` | One weighted sum of everything the cell reads |
| `b` | Learned bias: the estimate without input |
| Bound | Squash into the target range plus a margin: `c` is the range's centre, `r` its half-width times (1 + margin). Keeps estimates in range and makes cells in a circuit nonlinear |

One cell is a linear unit: it can't solve XOR. Two can ([study](/studies/circuit/circuits)).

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
| A single cell is nonlinear | Action R² 0.93 with 16 branches against 0.50 linear ([nonlinearity](/studies/cell/nonlinear-surprise)) |
| No gain in the agent once pools compete | 4 → 1 branches: −0.01 to −0.02 ([ablation](/studies/agent/ablation)) |
| Still useful without shared pools | Chase 0.90 with, 0.80 without ([ablation](/studies/agent/ablation)) |

The nonlinearity now comes from cells working together rather than from inside one cell.

## Evidence [#evidence]

| Capability | Result |
|---|---|
| Next-frame prediction, linear dynamics | R² 0.78; the best linear fit reaches 0.79 ([benchmark](/studies/cell/world-benchmark)) |
| Surprise at a new speed | AUC 0.98; false alarms 2% ([study](/studies/cell/nonlinear-surprise#surprise)) |
| Relearning a changed world | R² 0.15 → 0.73 within 2000 frames ([benchmark](/studies/cell/world-benchmark#relearning)) |
| Bounded output | Better or equal on every task ([study](/studies/cell/estimator-layer#squash)) |
| Speed | 262,000 cells step in 3–10 ms on the GPU ([study](/studies/cell/estimator-layer#cost)) |

## Where circuits use a simpler cell [#differences]

| Part | Pools (`arlu/layer.py`, the agent) | Circuits (`arlu/circuit.py`) |
|---|---|---|
| Surprise `y`, error spread `v` | Yes | None; a tolerance relative to the truth's typical jump ([study](/studies/circuit/tolerance)) |
| Update weighted by surprise | Yes; the agent fails without it ([ablation](/studies/agent/ablation)) | No |
| Output range | 0 to 1 | −1 to +1 |
| Slope of the bound | Ignored | Ignored for the output cell, used for the others |

Surprise as a learning gate failed in circuits ([study](/studies/circuit/tolerance#principles)); updates weighted by surprise are still an [idea to reconsider](/ideas#first).

## Code [#code]

| File | Role |
|---|---|
| `arlu/layer.py` | `EstimatorLayer`: many cells stepped together; the reference |
| `arlu/estimator.py` | One unbounded cell in numpy; the layer matches it to rounding |

Earlier cells ([v0 to v3](/archive/models), [competitive](/archive/models/competitive),
[scratch](/archive/models/scratch)) are in the archive.

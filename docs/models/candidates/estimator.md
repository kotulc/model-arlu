---
title: Estimator Cell
description: "A local estimator: normalized LMS from noisy input to a dynamic target with a learned bias; fires on surprise (large error in either direction); learning gated from outside. 6 parameters, two of them (R, hysteresis) under test for removal."
status: experimental
model: v3
---

# Estimator cell

Code: `arlu/estimator.py`. The [competitive cell's](/models/candidates/competitive) learning
rule, with firing moved from the drive to the error, and an external learning gate.

## Equations [#equations]

```math
z = w\cdot x + b,\qquad e = T - z,\qquad
y:\ 0\to1\ \text{at}\ R\,|e|\ge\theta,\ 1\to0\ \text{below}\ \theta-h
```

```math
\dot w = g\,e\,x,\qquad \dot b = g\,e,\qquad
g = \ell\,\frac{\eta\,R^2}{\varepsilon+R^2\max(q,\ \|x\|^2+1)}
```

```math
\dot R=\rho\,(1-R)-\gamma\,y,\qquad \dot q=\rho\,(\|x\|^2+1-q)
```

| Term | Role |
|---|---|
| `z` | The cell's estimate of its target: its output |
| `T` | Target, set by the task (e.g. the next value of a pixel) |
| `y` | Surprise: fires while the error is large, in either direction |
| `ℓ` | Learning gate in [0, 1], set from outside per cell or per population |
| `R` | Resource drained while surprised: adapts the surprise signal. Under normalization its fade of the gain cancels unless `R` is below 0.1 |
| `max(q, ‖x‖² + 1)` | Weak input is scaled by the remembered input power |

One Euler step per call; the estimate and firing use the state before the step.

## State and parameters [#parameters]

| State | Start |
|---|---|
| `w` (signed) | given |
| `b` (signed) | 0 |
| `R` in [0, 1] | 1 |
| `q` ≥ 0 | 0 |
| `y` in `{0, 1}` | 0 |

| Parameter | Default | Role |
|---|---|---|
| `eta` (η) | 1.0 /s | Learning rate (0.1 per frame at 0.1 s frames) |
| `theta` (θ) | 0.25 | Surprise threshold, in target units |
| `rho` (ρ) | 0.05 /s | Resource recovery; rate of `q` |
| `gamma` (γ) | 0.1 /s | Resource drain while surprised; 0 removes `R` |
| `hyst` (`h`) | 0.05 | Surprise hysteresis; 0 removes it |
| `eps` (ε) | 0.01 | Normalization regularizer |

## Behavior [#behavior]

From the [world benchmark](/studies/world-benchmark) (32-pixel world, noise σ 0.1):

| Capability | Result |
|---|---|
| Next-frame prediction, linear dynamics | R² 0.78, against a batch ridge ceiling of 0.79 |
| Action-conditioned dynamics | R² 0.83 with one pool per action, 0.50 with the action as input |
| Surprise on novel dynamics / noise burst | AUC 0.94–0.99 / ≈ 1.0 |
| Relearning a changed world, learning on | R² 0.15 → 0.73 within 2000 frames |
| `R` and hysteresis | No effect on learning; `R` lowers false alarms under heavy noise but also out-of-distribution AUC |

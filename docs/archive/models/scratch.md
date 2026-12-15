---
title: Scratch Cell
description: "Retired 2026-12-09. A single-resource threshold cell: a delta rule toward the threshold on the fatigued drive, with weight decay proportional to the error, resource depletion while firing, and hysteresis."
status: retired
model: v3
---

# Scratch cell

> **Archived.** The current model is described under [Models](/models).

Code: `arlu/scratch_cell.py`. One cell, inputs already combined by the experiment.

**Retired 2026-12-09.** Moved to a `z` target with a normalized update, the scratch cell is the
[competitive cell](/archive/models/competitive) plus its decay term `c|e|w`, and that decay
silences it ([study](/archive/studies/competitive-bias)). The code stays as a reference in comparisons.

## Equations [#equations]

```math
d = R\,w\cdot u,\qquad y:\ 0\to1\ \text{at}\ d\ge1,\ 1\to0\ \text{below}\ 1-h
```

```math
e = 1-d,\qquad \dot w = \eta\,\big(e\,R\,u - c\,|e|\,w\big)
```

| Resource | Step of length `h_t` |
|---|---|
| Firing | `R ← max(0, R − h_t · depletion)` |
| Silent | `R ← 1 − (1 − R) e^{−h_t · recovery}` (exact) |

Drive and latch use the start-of-step state; weights take an Euler step.

## State and parameters [#parameters]

| State | Range | Start |
|---|---|---|
| `w` | signed, unbounded | given |
| `R` | [0, 1] | 1 |
| `firing` | bool | false |

| Parameter | Default | Role |
|---|---|---|
| `eta` | 0.3 | Learning rate |
| `recovery` | 0.05 /s | Resource recovery |
| `depletion` | 0.1 /s | Resource drain while firing |
| `competition` (`c`) | 0.025 | Weight decay scaled by `\|e\|` |
| `hysteresis` (`h`) | 0.05 | Firing stops below `1 − h` |

## Observed behavior [#behavior]

From the [first comparison](/archive/studies/competitive) (100 synapses, default parameters):

| Property | Result |
|---|---|
| Rhythm | 0.14 s intervals (CV 0.11) on persistent input |
| Differentiation | Yes on steady input (signal − background weight +0.66), by draining `R` to 0.05 and growing compensatory weights |
| Stimulus-specific novelty | No (new half 0.22 vs familiar 0.30) |
| Silence | Forgets: `c\|e\|w` decays weights at about 0.0075 /s with no input; silent after 10 min |
| Stability | Diverges on strong input at 1000 synapses: Euler gain `η h ‖u‖²` ≈ 12 exceeds 2 |
| Capacity | AUC 0.49 (silent) at K 20; inverted (Hebbian sign) at 1000 synapses |
| Control signal | Not supported: the target is fixed at the threshold |

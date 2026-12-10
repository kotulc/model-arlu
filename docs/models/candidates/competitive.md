---
title: Competitive Cell
description: "A minimal cell that learns a target drive for z = w·x by normalized LMS, faded by one cell resource and normalized by a remembered input power. Firing with hysteresis is a byproduct; fatigue gates firing, not learning. 4 parameters."
status: experimental
model: v3
---

# Competitive cell

Code: `arlu/competitive.py`. Arrays broadcast over cells; parameters may be per cell. Grew
from a supplied specification over two rounds ([v1](/studies/competitive),
[v2](/studies/competitive-v2)); the name is historical, it no longer has a competition term.

## Equations [#equations]

```math
z = w\cdot x,\qquad d = R\,z,\qquad y:\ 0\to1\ \text{at}\ d\ge1,\ 1\to0\ \text{below}\ 1-h
```

```math
\dot w=\eta\,\frac{R^2\,(T-z)\,x}{\varepsilon+R^2\max(q,\|x\|^2)},\qquad
\dot R=\rho\,(1-R)-\gamma\,y,\qquad \dot q=\rho\,(\|x\|^2-q)
```

| Term | Role |
|---|---|
| `z` | Learned (intended) drive: the cell's output and representation |
| `d = R z` | Effective drive: only decides firing |
| `T` | Target drive: the threshold 1 when self-regulating, or a control signal |
| `R²` in the gain | Plasticity fades with fatigue; the cell never raises weights to make up for it |
| `max(q, ‖x‖²)` | Weak input (noise alone) is scaled by the remembered signal power; a sudden strong input never gets more than a normalized LMS step |

Integration: simultaneous Euler step, `R` clipped to [0, 1], latch takes the activation used.
`window` holds `w` fixed over K steps and applies the summed update once (matches per-step
integration to ≤ 1e-4 for windows of 0.1–10 s).

## State and parameters [#parameters]

| State | Range | Start |
|---|---|---|
| `w` | signed, unclipped | given |
| `R` | [0, 1] | 1 |
| `q` | ≥ 0 | 0 |
| `y` | {0, 1} | 0 |

| Parameter | Default | Role |
|---|---|---|
| `eta` (η) | 0.01 /s | Learning rate (0.1–1 for control tasks) |
| `rho` (ρ) | 0.05 /s | Resource recovery; rate of the power memory `q` (about 20 s) |
| `gamma` (γ) | 0.1 /s | Resource drain while firing |
| `hyst` (`h`) | 0.05 | Firing stops below `1 − h`; sets the rhythm |
| `eps` (ε) | 0.01 | Normalization regularizer |

Removed from the specification: competition β and weight decay λ (no measurable effect in any
test), and the target on `d` (it caused compensatory weight growth).

## Behavior [#behavior]

### Control: learning a target drive across noise [#control]

Held-out test, learning off, R² of `z` against `T`. Levels: four patterns with drives 0.4,
0.8, 1.3, 1.8, 4 s each, separated by 4 s of background at 0.5. Track: `T = 1 + 0.6 sin(3πs)`
for a latent `s` drifting under tuned inputs. Background noise uniform in [0, α], redrawn
every 0.25 s.

| Background | Levels, η 0.1 / 1 | Track, η 0.1 / 1 | Largest weight |
|---|---|---|---|
| None | 0.40 / 0.40 | 0.99 / 1.00 | 0.14–0.22 |
| α 0.1 | 0.93 / 0.99 | 0.99 / 1.00 | 0.14–0.23 |
| α 0.3 | 0.99 / 0.99 | 0.98 / 0.98 | 0.10–0.12 |
| α 1.0 | 0.91 / 0.91 | 0.86 / 0.89 | 0.07–0.10 |
| Sparse: α 0.3 on 10% of inputs | 0.60 / 0.73 | 0.98 / 0.98 | 0.13–0.34 |
| Tonic floor 0.1 + α 0.02 | 1.00 / 1.00 | 1.00 / 1.00 | 0.11–0.13 |

- Pattern levels are learned exactly in every background (0.40 / 0.80 / 1.30 / 1.80 clean).
- The clean and sparse failures are in the gaps: with no input `z = 0`, so a resting drive of
  0.5 needs some input. Background activity acts as the bias.
- Heavy noise (α 1, input power comparable to the patterns) compresses levels by about 10%.
- Firing is about 0.6 of high-target time: fatigue gates output, the learned drive stays on target.

### Self-regulation (`T` = threshold) [#self]

10×10 trait protocols, 2 seeds, η 0.01; firing share of stimulus time:

| Trait | Competitive, no noise / noise | Baseline (v3), no noise |
|---|---|---|
| Novelty, first 10 s | 0.68 / 0.75 | 0.54 |
| Habituated, after 300 s | 0.04 / 0.05 | 0.32 |
| New half after habituation / familiar return | **0.50 / 0.10** | 0.56 / 0.41 |
| Familiar after 10 min rest | 0.14 / 1.0 | 0.42 |
| Oddball rare / frequent | 1.0 / 0.71 | 0.91 / 0.44 |
| Spontaneous firing | 0 / 0.001 | 0 |

| Regime (100 synapses) | Result |
|---|---|
| Persistent signal | Settles just under threshold: 1–4% firing |
| Intermittent signal | Fires 0.73–0.95 during signal, 0 on background |
| Noise-only input | Learns a slow bias toward threshold (drift 0.01–0.8 per hour; highest for sparse noise); noise during rest erases familiarity |
| η 0.1 | Familiar input goes fully silent; novelty 0.49 |

### Temporal association [#temporal]

A single cell has no memory beyond `R`. A hidden layer of self-regulating cells with varied
rates (×/÷ 8) and hysteresis (0.02–0.5), on a tonic background (floor 0.1 + α 0.02), gives a
rhythmic basis whose phase the cue resets. A readout cell learns a delayed target from it.

Target 1.5 for 1 s at a lag after a 0.5 s cue, 0.5 otherwise; held-out R², readout η 0.1:

| Hidden cells (firing) | Lag 1 s | 2 s | 4 s | 8 s |
|---|---|---|---|---|
| 200 (0.25) | 0.51 | 0.39 | 0.25 | 0.06 |
| 400 (0.19) | 0.53 | 0.47 | 0.25 | 0.08 |
| v2 rule with β, λ, 200 cells | 0.53 | 0.30 | 0.16 | — |

- Readout η 0.03 is too slow (R² ≤ 0.15 at every lag).
- Reach ends near 4 s: timing diffuses with noise. Plastic recurrence made it worse (v2).

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Unit tests | `python -m pytest tests/test_competitive.py` | — |
| Control across noise | `python scripts/target.py noise` | `results/competitive-iter/target-noise.json` |
| Delay | `python scripts/target.py delay-min` | `target-delay-min.json` |
| Traits, regimes | `python scripts/screen.py traits-min`, `space-min` | `traits-min.json`, `space-min.json` |

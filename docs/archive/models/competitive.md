---
title: Competitive Cell
description: "A minimal cell that learns a target drive for z = w·x + b by normalized LMS, faded by one cell resource and normalized by a remembered input power, with a learned bias. Firing with hysteresis is a byproduct; fatigue gates firing, not learning. 4 parameters."
status: experimental
model: v3
---

# Competitive cell

> **Archived.** The current model is described under [Models](/models).

**Superseded 2026-12-10** by the [estimator cell](/models/cell): the same
learning rule, with firing on error instead of on drive.

Code: `arlu/competitive.py`. Arrays broadcast over cells; parameters may be per cell. Grew
from a supplied specification over three rounds ([v1](/archive/studies/competitive),
[v2](/archive/studies/competitive-v2), [bias](/archive/studies/competitive-bias)); the name is historical, it no
longer has a competition term.

## Equations [#equations]

```math
z = w\cdot x + b,\qquad d = R\,z,\qquad y:\ 0\to1\ \text{at}\ d\ge1,\ 1\to0\ \text{below}\ 1-h
```

```math
\dot w = g\,(T-z)\,x,\qquad \dot b = g\,(T-z),\qquad
g = \frac{\eta\,R^2}{\varepsilon+R^2\max(q,\ \|x\|^2+1)}
```

```math
\dot R=\rho\,(1-R)-\gamma\,y,\qquad \dot q=\rho\,(\|x\|^2+1-q)
```

| Term | Role |
|---|---|
| `z` | Learned (intended) drive: the cell's output and representation |
| `b` | Learned bias: the weight of a constant input of 1; holds the drive wanted without input |
| `d = R z` | Effective drive: only decides firing |
| `T` | Target drive: the threshold 1 when self-regulating, or a control signal |
| `R²` in the gain | Plasticity fades with fatigue; the cell never raises weights to make up for it |
| `max(q, ‖x‖² + 1)` | Weak input (noise alone) is scaled by the remembered signal power; a sudden strong input never gets more than a normalized LMS step |

Integration: simultaneous Euler step, `R` clipped to [0, 1], latch takes the activation used.
`window` holds `w` and `b` fixed over K steps and applies the summed update once.

## State and parameters [#parameters]

| State | Range | Start |
|---|---|---|
| `w` | signed, unclipped | given |
| `b` | signed, unclipped | 0 |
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

| Removed or rejected | Why | Study |
|---|---|---|
| Competition β, decay λ | No measurable effect | [v1](/archive/studies/competitive#ablations), [v2](/archive/studies/competitive-v2) |
| Target on `d` | Compensatory weight growth; sustained targets unreachable | [v2](/archive/studies/competitive-v2#space) |
| Weight decay `c\|e\|w` | Fights the target at every strength | [bias](/archive/studies/competitive-bias) |
| Fixed random bias | Resting drive right only by chance | [bias](/archive/studies/competitive-bias) |

## Behavior [#behavior]

### Control: learning a target drive across noise [#control]

Held-out test, learning off, R² of `z` against `T`. Levels: four patterns with drives 0.4,
0.8, 1.3, 1.8, 4 s each, separated by 4 s of background at 0.5. Track: `T = 1 + 0.6 sin(3πs)`
for a latent `s` drifting under tuned inputs. Background noise uniform in [0, α], redrawn
every 0.25 s.

| Background | Levels, η 0.1 / 1 | Track, η 0.1 / 1 | Largest weight |
|---|---|---|---|
| None | 1.00 / 1.00 | 1.00 / 1.00 | 0.11–0.16 |
| α 0.1 | 1.00 / 1.00 | 0.99 / 1.00 | 0.11–0.14 |
| α 0.3 | 0.99 / 0.99 | 0.98 / 0.98 | 0.10–0.12 |
| α 1.0 | 0.92 / 0.92 | 0.86 / 0.89 | 0.07–0.10 |
| Sparse: α 0.3 on 10% of inputs | 1.00 / 1.00 | 0.98 / 0.99 | 0.11–0.15 |
| Tonic floor 0.1 + α 0.02 | 1.00 / 1.00 | 1.00 / 1.00 | 0.11–0.13 |

- Levels and the resting drive are exact in every background up to α 0.3 (0.50 / 0.40 / 0.80 /
  1.30 / 1.80 clean). Without the bias, clean and sparse gaps fail (R² 0.40 and 0.60).
- Heavy noise (α 1, input power comparable to the patterns) compresses levels by about 10%.
- Firing is about 0.6 of high-target time: fatigue gates output, the learned drive stays on target.

### Self-regulation (`T` = threshold) [#self]

10×10 trait protocols, 2 seeds, η 0.01; firing share of stimulus time:

| Trait | Competitive, no noise / noise | Baseline (v3), no noise |
|---|---|---|
| Novelty, first 10 s | 0.68 / 0.75 | 0.54 |
| Habituated, after 300 s | 0.04 / 0.05 | 0.32 |
| New half after habituation / familiar return | **0.49 / 0.11** | 0.56 / 0.41 |
| Familiar after 10 min rest | 0.69 / 0.91 | 0.42 |
| Oddball rare / frequent | 1.0 / 0.87 | 0.91 / 0.44 |
| Firing to the cycle, last minute | 0.52 / 0.69 | 0.34 |
| Spontaneous firing | 0 / 0 | 0 |

| Regime (100 synapses) | Result |
|---|---|
| Silence | Silent. The bias approaches the threshold from below and never crosses it: the cell is primed, not a pacemaker |
| Persistent signal | Settles just under threshold: 0.4–4% firing |
| Intermittent signal | Fires 0.75–0.91 during signal, 0 on background |
| Noise-only input | Fires 1–5%; weight drift 0.0001–0.02 per hour |
| η 0.1 | Familiar input goes fully silent; novelty 0.49 |

- Familiarity fades over a rest, in silence (the bias rises) as in noise.

### Temporal association [#temporal]

A single cell has no memory beyond `R`. A hidden layer of self-regulating cells with varied
rates (×/÷ 8) and hysteresis (0.02–0.5) gives a rhythmic basis whose phase the cue resets. A
readout cell learns a delayed target from it.

Target 1.5 for 1 s at a lag after a 0.5 s cue, 0.5 otherwise; held-out R², readout η 0.1:

| Background, hidden cells (firing) | Lag 1 s | 2 s | 4 s | 8 s |
|---|---|---|---|---|
| Tonic floor 0.1 + α 0.02, 200 (0.25) | 0.52 | 0.39 | 0.26 | 0.05 |
| Tonic, 400 (0.19) | 0.53 | 0.46 | 0.27 | 0.08 |
| Noise α 0.1 only, 200 (0.21) | 0.40 | 0.28 | 0.13 | 0.05 |
| Noise only, 400 (0.17) | 0.41 | 0.29 | 0.16 | 0.06 |

- The bias lets noise alone drive a usable basis (without it: 0.26 / 0.09 / 0 at 1 / 2 / 4 s).
- Reach ends near 4 s: timing diffuses with noise. Plastic recurrence made it worse (v2).

### Populations [#population]

200 random cells (rates ×/÷ 2), 10×10 stimulus blocks with noise; decoding is leave-one-out over
five cycled patterns.

| Metric | Competitive | Baseline (v3) |
|---|---|---|
| Decode from firing / from mean `z` | 0.97 / 0.97 (clean input 0.97 / 1.00) | 1.00 / 1.00 |
| Receptive-field similarity (start 0) | **0.15** (clean 0.07) | 0.80 |
| Rest-block firing | 0 | 0.07 |
| Mean `z`: rest / stimulus blocks | 0.54–0.78 / 1.04–1.28 | — |
| Response dimensions (participation ratio) | 1.08–1.16 | 1.17 |
| Identical cells: decode firing / `z` | 0.87 / 0.97 | 0.73 / 0.97 |

- The bias absorbs drive shared by every input, so receptive fields stay diverse.
- Responses remain close to one-dimensional.

## Reproduce [#reproduce]

| Part | Command | Record |
|---|---|---|
| Unit tests | `python -m pytest tests/test_competitive.py` | — |
| Control across noise | `python scripts/target.py noise` | `results/competitive-iter/target-noise.json` |
| Delay | `python scripts/target.py delay-min` | `target-delay-min.json` |
| Traits, regimes | `python scripts/screen.py traits-min`, `space-min` | `traits-min.json`, `space-min.json` |
| Population | `python scripts/compare_population.py adopted` | `results/competitive/population-adopted.json` |

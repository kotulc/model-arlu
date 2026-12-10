---
title: Drive-Tracking Candidates
folder_title: Candidates · Drive tracking
description: "Direction for the next model: cells learn to produce a target drive for learned patterns under noise; firing is a byproduct of self-regulation. Two minimal candidate cells, the competitive cell and the scratch cell."
status: experimental
model: v3
---

# Drive-tracking candidates

Two minimal cells under evaluation as alternatives to the [v3](/models/v3) baseline. Neither
is a model version yet; v3 stays the reference until one is adopted.

## Direction [#direction]

| Principle | Meaning |
|---|---|
| Drive is the output | A cell's learned drive `z = w·x` for a stimulus is its representation. Its value lies in the drive, not in crossing a threshold |
| Learn a target drive | Each cell learns to produce a target drive rate `T` for the patterns it sees: the threshold when self-regulating, or a control signal |
| Generalize under noise | Targets are learned across noise levels, so the weights represent the signal set rather than single samples |
| Firing is a byproduct | Binary activation comes from a cell regulating itself in noise (fatigue plus hysteresis). It is a convenient temporal signal: onsets, rhythm, phase |
| Novelty detection | Familiar patterns settle just under threshold and stay silent; new patterns fire. Expected and useful, not the goal |
| Minimal | Few parameters, one resource per cell, no per-synapse state |

Noise range and concentration are experimental variables, not fixed properties of the
environment.

## Candidates [#candidates]

| | [Competitive cell](/models/candidates/competitive) | [Scratch cell](/models/candidates/scratch) |
|---|---|---|
| Code | `arlu/competitive.py` | `arlu/scratch_cell.py` |
| Target applies to | Learned drive `z` (fatigue gates firing only) | Effective drive `d = R z` |
| Update | Normalized LMS, faded by `R²`, normalized by remembered input power | Unnormalized delta rule, scaled by `R`, with weight decay `∝ \|e\|` |
| Parameters | 4 (+ ε): η, ρ, γ, hyst | 5: η, recovery, depletion, competition, hysteresis |
| State per cell | `w`, `R`, `q`, latch `y` | `w`, `R`, latch |
| Control signal | Learns arbitrary `T(t)` (tracking R² 0.99) | Threshold only |
| Main weakness | Noise-only input teaches a slow bias; temporal reach about 4 s | Diverges on strong input; forgets in silence; no stimulus-specific novelty |

## Open questions [#open]

| Question | Options |
|---|---|
| Noise-only learning | Accept (bounded, slow); a slower or peak-holding power memory; a lower target when input is weak |
| Temporal reach | Fixed (non-plastic) recurrence; a second hidden layer; more cells; a per-synapse input trace |
| Scratch cell | Keep as is, or move its target to `z` and normalize its update (it would then converge on the competitive cell) |

Studies: [first comparison](/studies/competitive), [v2: hysteresis, power memory, target
drive](/studies/competitive-v2).

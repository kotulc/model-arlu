---
title: Drive-Tracking Candidates
folder_title: Candidates · Drive tracking
description: "Direction for the next model: cells learn to produce a target drive for learned patterns under noise; firing is a byproduct of self-regulation. One active candidate, the competitive cell; the scratch cell is retired."
status: experimental
model: v3
---

# Drive-tracking candidates

Minimal cells evaluated as alternatives to the [v3](/models/v3) baseline. None is a model
version yet; v3 stays the reference until a candidate is adopted as one.

## Direction [#direction]

| Principle | Meaning |
|---|---|
| Drive is the output | A cell's learned drive `z = w·x + b` for a stimulus is its representation. Its value lies in the drive, not in crossing a threshold |
| Learn a target drive | Each cell learns to produce a target drive rate `T` for the patterns it sees: the threshold when self-regulating, or a control signal |
| Generalize under noise | Targets are learned across noise levels, so the weights represent the signal set rather than single samples |
| Firing is a byproduct | Binary activation comes from a cell regulating itself in noise (fatigue plus hysteresis). It is a convenient temporal signal: onsets, rhythm, phase |
| Novelty detection | Familiar patterns settle just under threshold and stay silent; new patterns fire. Expected and useful, not the goal |
| Minimal | Few parameters, one resource per cell, no per-synapse state |

Noise range and concentration are experimental variables, not fixed properties of the
environment.

## Candidates [#candidates]

| Candidate | Status | Summary |
|---|---|---|
| [Competitive cell](/models/candidates/competitive) | Active | Normalized LMS toward a target for `z = w·x + b`, faded by one cell resource; learned bias; 4 parameters (+ ε) |
| [Scratch cell](/models/candidates/scratch) | Retired 2026-12-09 | Delta rule toward the threshold on `d = R z` with error-scaled decay |

| Decision (2026-12-09) | Reason |
|---|---|
| Target on `z`, not `d` | A `d` target makes cells grow weights to make up for fatigue ([v2](/studies/competitive-v2#space)) |
| Drop competition β and decay λ | No measurable effect ([v2](/studies/competitive-v2)) |
| Learned bias | Holds a resting drive without input; best control and temporal basis; diverse receptive fields ([study](/studies/competitive-bias)) |
| No weight decay; no fixed bias | Decay fights the target at every strength; a fixed bias is right only by chance ([study](/studies/competitive-bias)) |
| Retire the scratch cell | Moved to a `z` target with normalization it is the competitive cell plus decay, which collapses it ([study](/studies/competitive-bias)) |

## Open questions [#open]

| Question | Options |
|---|---|
| Noise-only learning | Accept (bounded, slow); a slower or peak-holding power memory; a lower target when input is weak |
| Temporal reach | Fixed (non-plastic) recurrence; a second hidden layer; more cells; a per-synapse input trace |
| Familiarity after rest | Erased by silence (the bias rises toward threshold) and by noise; a slower bias, or accept |
| Population dimensionality | Responses stay close to one-dimensional (participation ratio about 1) |

Studies: [first comparison](/studies/competitive), [v2: hysteresis, power memory, target
drive](/studies/competitive-v2), [bias and decay options](/studies/competitive-bias).

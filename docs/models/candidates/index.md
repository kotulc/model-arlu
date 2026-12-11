---
title: Drive-Tracking Candidates
folder_title: Candidates · Drive tracking
description: "Direction for the next model: capture the computational capabilities of neurons and networks, not biological fidelity. Cells map noisy input to a target drive; populations predict the state of a dynamical system; firing signals surprise. Active candidate: the estimator cell."
status: experimental
model: v3
---

# Drive-tracking candidates

Minimal cells evaluated as alternatives to the [v3](/models/v3) baseline. None is a model
version yet; v3 stays the reference until a candidate is adopted as one.

## Vision [#vision]

Set 2026-12-10; it governs every later study and iteration.

The goal is a model that captures the computational capabilities of biological neurons and
networks: information processing, scaling through networks, and adaptation and learning.
Biology is the inspiration, as for ANNs, not the specification. Replicating biological traits
or mechanisms is no longer a goal in itself.

| Level | Role |
|---|---|
| Cell | A local estimator: maps its input `x` plus noise to a target drive `T`. Tracking `T` is its optimization goal; its estimate `z` is its output |
| Target | Dynamic, set by the task. For a population modelling a dynamical system, the targets are that system's changing state, e.g. pixel values of a game screen, with the action as part of `x` |
| Activation | A surprise signal: the cell fires when its error \|T − z\| is large, in either direction. A simple out-of-distribution detector for use downstream, and a way to tell neighbours how familiar the input is |
| Learning | Enabled or disabled from outside, per cell or per population |
| Population | Prediction is a population property. Cells in a pool, and pools linked by recurrence, iterate and settle to a prediction; settling steps need not align with frames |
| Noise | Injected at varied intensity during learning, so the input-to-target map is general and durable |

| Principle | Meaning |
|---|---|
| Capability over fidelity | Judge a mechanism by accuracy, generalization, scaling, and adaptation |
| Minimal | The fewest parameters and state that keep a capability; mechanisms are dropped once tests show they add nothing |
| Test before removing | A mechanism is removed only after a test shows it is not a useful learning mechanism |

## Candidates [#candidates]

| Candidate | Status | Summary |
|---|---|---|
| [Estimator cell](/models/candidates/estimator) | Active | Normalized LMS from `x` to a dynamic target, learned bias, firing on error, external learning gate; 6 parameters |
| [Competitive cell](/models/candidates/competitive) | Superseded 2026-12-10 | Same learning rule; fires on its fatigued drive rather than on error |
| [Scratch cell](/models/candidates/scratch) | Retired 2026-12-09 | Delta rule toward the threshold on `d = R z` with error-scaled decay |

| Decision | Date | Reason |
|---|---|---|
| Target on `z`, not `d` | 2026-12-09 | A `d` target makes cells grow weights to make up for fatigue ([v2](/studies/competitive-v2#space)) |
| Drop competition β and decay λ | 2026-12-09 | No measurable effect ([v2](/studies/competitive-v2)) |
| Learned bias | 2026-12-09 | Holds a resting drive without input; best control and temporal basis ([study](/studies/competitive-bias)) |
| No weight decay; no fixed bias; retire the scratch cell | 2026-12-09 | Decay fights the target; a fixed bias is right only by chance ([study](/studies/competitive-bias)) |
| Firing on error, both directions | 2026-12-10 | Activation is a surprise signal, not a drive threshold |
| Familiarity may fade over rest | 2026-12-10 | Signals that must be kept are relearned when present |

## Open questions [#open]

| Question | Status |
|---|---|
| Keep the resource `R` and hysteresis? | Tested in the [world benchmark](/studies/world-benchmark): neither affects learning; `R` only adapts firing and lowers out-of-distribution detection. Awaiting a decision |
| Nonlinearity | A network of linear estimators is linear. Action-gated pools supply the conjunction in the benchmark; where nonlinearity should come from in general is open |
| Population recurrence | Neighbour estimates as input work but trail explicit history (R² 0.56 vs 0.78) |
| Population dimensionality | Responses of self-regulating populations are about one-dimensional. **Next study:** connectivity masks (`python scripts/compare_population.py masks`); local neighbourhoods fit the new direction |
| Temporal reach | About 4 s through a hidden layer under self-regulation; to revisit with pools and recurrence |

Studies: [first comparison](/studies/competitive), [v2](/studies/competitive-v2), [bias and
decay options](/studies/competitive-bias), [world benchmark](/studies/world-benchmark).

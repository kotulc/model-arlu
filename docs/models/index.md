---
title: Model Versions
folder_title: Models
description: "Every version of the ARLU model, its status, code tag, and the studies run on it."
---

# Model versions

Each model version is a frozen specification with its own pages and a code tag. Studies
name the version they ran on, so a result can always be traced to its equations and code.

| Version | Status | Summary | Code | Studies |
|---|---|---|---|---|
| [v3](/models/v3) | Draft | Continuous rework: activity-driven synaptic depression, firing hysteresis with an emergent rhythm, a depressing background bias (pacemakers above 1), learning toward a self-regulating target drive, heterosynaptic forgetting with consolidation; 7 parameters | branch `model-v3` | — |
| [v2](/models/v2) | Pinned | Rhythm-signed tags biased by resources; firing-against-target credit; windowed homeostatic consolidation; signed weights; unused-input decay; 6 parameters | tag `model-v2` | [Baseline](/studies/v2-baseline) |
| [v1](/models/v1) | Superseded | Signed tags, competitive consolidation, temporal preference; 8 parameters | tag `model-v1` | [Baseline](/studies/v1-baseline) |
| [v0](/models/v0) | Superseded | Transient suppression and association, resource-gated consolidation; 14 parameters | tag `model-v0` | [Initial characterization](/studies/initial-characterization) |

## Candidates [#candidates]

Alternatives under evaluation, not yet versions. See [drive-tracking
candidates](/models/candidates) for the vision they serve (set 2026-12-10: computational
capability, not biological fidelity).

| Candidate | Summary | Code | Studies |
|---|---|---|---|
| [Estimator cell](/models/candidates/estimator) | Active. One weighted sum with a learned bias and a bounded output: normalized LMS to a dynamic target, firing on calibrated surprise, external learning gate | `arlu/layer.py`, `arlu/bank.py`, `arlu/estimator.py` | [World benchmark](/studies/world-benchmark), [nonlinearity](/studies/nonlinear-surprise), [layer](/studies/estimator-layer), [circuits](/studies/circuits) |
| [Circuits and populations](/models/candidates/circuits) | Active, current focus. Small random circuits of estimator cells that learn side by side; the most accurate answers | `arlu/circuit.py`, `scripts/act.py` | [Overproduce and prune](/studies/prune), [learning to act](/studies/act) |
| [Estimator agent](/models/candidates/agent) | Active. World model, self, value, reward, and planner from estimator pools; any frames, discrete actions | `arlu/agent.py` | [Forage agent](/studies/forage-agent), [general agent](/studies/general-agent), [ablation](/studies/ablation) |
| [Competitive cell](/models/candidates/competitive) | Superseded by the estimator cell. Learns a target drive for `z = w·x + b` by normalized LMS faded by one cell resource, with a learned bias; firing with hysteresis is a byproduct; 4 parameters | `arlu/competitive.py` | [v1](/studies/competitive), [v2](/studies/competitive-v2), [bias](/studies/competitive-bias) |
| [Scratch cell](/models/candidates/scratch) | Retired. Delta rule toward the threshold on the fatigued drive, error-scaled weight decay; 5 parameters | `arlu/scratch_cell.py` | [v1](/studies/competitive), [bias](/studies/competitive-bias) |

## How versions are recorded [#recording]

| Record | Where | Rule |
|---|---|---|
| Specification | `docs/models/vN/` | Frozen once superseded; later changes go in a new version |
| Code | `arlu/` on `main`, `MODEL` in `arlu/model.py` | Tag the last commit of a version `model-vN` before replacing it |
| Results | `results/<study>/*.json` | Each record carries the model version, commit, parameters, settings, and metrics |
| Studies | `docs/studies/`, frontmatter `model: vN` | Shown as a **Model** label; filter by it in Browse |
| Dashboard | `site/components/` | Shows the current version only |

A new version starts when the equations, state, or parameter set change. Parameter
defaults, stimuli, and experiments can change within a version; studies record the values
they used.

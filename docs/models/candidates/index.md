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
| [Estimator cell](/models/candidates/estimator) | Active | One weighted sum with a learned bias and a bounded estimate, learning a dynamic target by normalized LMS; fires on calibrated surprise; external learning gate. Runs as a population layer |
| [Circuits and populations](/models/candidates/circuits) | Active, current focus | Small random circuits of estimator cells; every circuit in a population learns, the most accurate answers. **Start here for the current state** |
| [Estimator agent](/models/candidates/agent) | Active | World model, self, value, reward, and planner, all banks of estimator pools; learns any (C, H, W) environment online |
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
| Drop the resource `R` and hysteresis | 2026-12-10 | No effect on learning; `R` lowered detection ([benchmark](/studies/world-benchmark)) |
| Surprise as a z-score against the error spread calibrated while learning | 2026-12-11 | 8× fewer false alarms, same detection, one θ for every target scale ([study](/studies/nonlinear-surprise#surprise)) |
| Layer defaults: K 4 dendritic branches, signed sums, shared (convolutional) weights | 2026-12-11 | Most of the branch gain; shared weights match per-cell accuracy at 1/P the memory ([study](/studies/estimator-layer)). K 1 stays linear |
| Estimate bounded to the target range by a tanh, margin 0.1 (slope-free update) | 2026-12-11 | Better or equal on every task; makes K 1 nonlinear ([study](/studies/estimator-layer#squash)) |
| Directed branch leak 0.1 | 2026-12-11 | Rescued an agent seed whose branches of one sign had died; no effect in the ablation ([agent study](/studies/general-agent#ablation)) |
| Surprise pooling of shared updates (option) | 2026-12-11 | A small object in a large frame is not diluted; the agent's world pools use it ([agent study](/studies/general-agent)) |
| No input-power memory `q`; agent cells have one branch; no contest memory or curiosity | 2026-12-12 | No loss when removed together ([ablation](/studies/ablation)). K > 1 stays a layer option |
| The agent's self is its single most controllable channel | 2026-12-13 | Avoid 0.96 → 1.00; the agent could no longer choose to vanish ([agent](/models/candidates/agent)) |
| Circuits: many at random, all learn, the most accurate answers | 2026-12-13 | One recipe for puzzles and grids; replaces waking and sleeping cells ([study](/studies/prune)) |
| Every signal scaled automatically to −1..+1, rewards included | 2026-12-13 | Scores no longer depend on units; combinations become learnable ([study](/studies/act)) |
| Random moves are kept up for a while (circuits that act; no effect in the agent) | 2026-12-13 | Agents stop standing still ([study](/studies/act)) |

## Exploration area: propagation in populations [#exploration]

Recorded 2026-12-11 as the next major area: how estimates and surprise propagate and are
shared among cells, pools, and layers.

| Axis | Questions |
|---|---|
| Surprise as a learning signal | Gate or scale learning in downstream or connected pools by surprise: learn where predictions fail, stay fixed where they hold |
| Surprise as confidence | Weight a neighbour's estimate by its (delayed) surprise when integrating |
| Masking | Random vs local neighbourhoods vs structured masks; density; per-cell vs per-pool |
| Noise | Level, distribution, and schedule in training; noise on inputs vs targets vs communicated signals |
| Intra-pool connectivity | Cells reading neighbours' estimates; settling steps per frame; bounds on communicated estimates |
| Inter-pool connectivity | Feedforward stacks, pools reading other pools, recurrence between pools; what each pool targets |
| Recurrent processing | Settling vs frame-aligned updates; multi-step rollouts; reach over time |
| Layouts | Shared (convolutional), per-cell (locally connected), fully connected; mixing them across pools |
| Pool topologies | One input pool + hidden pool feeding back; several input pools; stacks. What a hidden pool targets. Neighbours read estimate + surprise together, or separate pools read each. Framework: `arlu/network.py` (pools wired by named signals; `scripts/configs.py`) |
| Per-dynamic pools | One pool per action or dynamic, learning under its control signal; route by lowest surprise without the signal: 90–96% correct ([study](/studies/dynamics-pools)). Without labels, pools recruited on novelty find the actions and match labelled accuracy ([study](/studies/recruit-pools)) |
| Agents | One [agent](/models/candidates/agent) learns four environments online: 0.8 forage and chase, 0.9 avoid, 0.4 catch (1 = hand-written policy; [study](/studies/general-agent)). Competing shared pools and learning from imagined frames raise catch from 0.47 to 0.74 (longer runs, exploration off), at a cost on forage ([study](/studies/catch)). Roles are assigned by design and the action routes the world model |
| Local specialization | Pools split simultaneous local dynamics without labels when competition is fair (error scaled by share of wins): 10 of 10 seeds ([study](/studies/local-pools)). Single-branch cells suffice, and spare pools stay mostly idle ([study](/studies/template)). Open: cells where objects meet |
| Depth | Hidden layers pay when the layer above sets their targets; reconstruction chains did not ([study](/studies/depth)). Open: the gap to backprop |
| Competition and depth | Together they predict hidden motion out of one layer's reach; each alone fails, and so does backprop without competition ([study](/studies/combined)). The agent uses competition ([study](/studies/catch)). Open: depth in the agent |
| Circuit formation | Current focus: [circuits and populations](/models/candidates/circuits). Small random circuits learn side by side from one broadcast error and the most accurate answers. One set of bounds covers logic, state, delay, and grids ([study](/studies/prune)); the same circuits learn to act in 13 of 14 tiny worlds ([study](/studies/act)). Steps on the way: [circuits](/studies/circuits), [memory](/studies/circuit-memory), [growing](/studies/grow) |
| Online adjustment | Surprise-gated learning as continuous adjustment after pools are trained on a base input distribution, not as the primary learning rule |

## Open questions [#open]

| Question | Status |
|---|---|
| Nonlinearity and layer | Dendritic branches inside the cell lead (action R² 0.93; [study](/studies/nonlinear-surprise)). As a torch layer (`arlu/layer.py`): K 4, signed, shared weights adopted ([layer study](/studies/estimator-layer)). Open: K 1 is linear; a minimum of 2 signed branches would make every cell nonlinear |
| Pools and recurrence | [Proposal](/studies/nonlinear-surprise#proposal): estimates exchanged within a frame, surprise across frames. With signed branches recurrence is stable without a bound ([layer study](/studies/estimator-layer#recurrence)). Surprise works as a pool-level switch: consolidate a pool when its surprise rate jumps, recruit another, route by the lower rate; per-cell surprise gating fails ([study](/studies/surprise-gate)) |
| Population dimensionality | Responses of self-regulating populations are about one-dimensional. Random connectivity and per-cell parameters in one estimator pool: no gain on local worlds ([study](/studies/heterogeneous)); to retest in hidden pools and on non-local worlds |
| Temporal reach | About 4 s through a hidden layer under self-regulation; to revisit with pools and recurrence |

Studies: [first comparison](/studies/competitive), [v2](/studies/competitive-v2), [bias and
decay options](/studies/competitive-bias), [world benchmark](/studies/world-benchmark),
[nonlinearity and surprise](/studies/nonlinear-surprise), [estimator layer](/studies/estimator-layer), [surprise gating](/studies/surprise-gate), [pool configurations](/studies/pool-configs), [heterogeneous populations](/studies/heterogeneous), [per-dynamic pools](/studies/dynamics-pools), [recruiting without labels](/studies/recruit-pools), [forage agent](/studies/forage-agent), [general agent](/studies/general-agent), [local specialization](/studies/local-pools), [minimal template](/studies/template), [depth](/studies/depth), [competition and depth](/studies/combined), [limits on catch](/studies/catch), [agent ablation](/studies/ablation), [circuits](/studies/circuits), [memory circuits](/studies/circuit-memory), [growing circuits](/studies/grow), [overproduce and prune](/studies/prune), [learning to act](/studies/act).

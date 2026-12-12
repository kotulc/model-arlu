---
title: General Agent - One Estimator Agent on Four Environments
description: "The estimator agent with one set of traits on four small environments: normalized scores 0.80 forage, 0.80 chase, 0.91 avoid, 0.41 catch (0 random, 1 a hand-written policy). Works when actions route the world model; a shared object pool and frame history add nothing. Cell ablations: bias, bound, and surprise pooling matter; power memory, leak, branch signs, and branches don't here."
date: 2026-12-11
model: v3
tags: [agent, world-model, selection, ablation]
---

# General agent: one estimator agent on four environments

The [estimator agent](/models/candidates/agent) with the same traits everywhere. It tests whether
estimator pools can support control when the roles (world model, value, reward) are assigned by
design; it is not evidence of self-organization (see [local
specialization](/studies/local-pools)).

## Environments and scores [#scores]

Score: mean reward over the last quarter of 10,000 steps, 0 = random, 1 = a hand-written policy.
5 seeds, mean (range).

| Environment | Task | Default | Shared pool | 1 earlier frame | Both |
|---|---|---|---|---|---|
| forage | Ring; reach food | 0.80 (0.75–0.84) | 0.77 | 0.80 | 0.82 |
| chase | 8 × 8 torus; reach food | 0.80 (0.78–0.82) | 0.83 | 0.80 | 0.85 |
| avoid | Dodge falling rocks | 0.91 (0.88–0.95) | 0.91 | 0.90 | 0.87 |
| catch | Catch a drifting ball | 0.41 (0.35–0.45) | 0.41 | 0.34 | 0.33 |
| Mean | | **0.729** | 0.732 | 0.708 | 0.717 |

The shared, action-independent pool and frame history are not worth keeping on this evidence.

## What made it work [#design]

| Change | Effect | Evidence |
|---|---|---|
| Scoring rollouts by n-step returns instead of the best value on the path | avoid 0.3 → 0.9: a hit on the way now counts | 2 seeds, 6000 steps |
| Borders read as 0 instead of wrapping | catch plateau about 0.3 → 0.4 | 3 seeds, 30,000 steps |
| Surprise pooling | Small objects are learned | [Ablation](#ablation) |

## Selection among candidate pools [#selection]

Mean over the four environments, 3 seeds; bad traits: η 0.2, θ 1.2, leak 0.

| Traits | 1 pool | 3 candidates | 3, traits drawn widely |
|---|---|---|---|
| Default | 0.72 | 0.71 | — |
| Bad | 0.32 | 0.44 | 0.49 |

Selection recovers part of the loss from bad traits; one seed in three still fails on forage and
catch.

## Routing the world model [#routing]

One-step skill (1 − error / no-change error) on the controlled object, random actions, 3 seeds.
Every unwired rule learns which pool to use under each action from who won.

| Routing | forage | catch | chase | avoid |
|---|---|---|---|---|
| One pool | 0.24 | 0.30 | 0.41 | 0.44 |
| Winner per frame | 0.24 | 0.30 | 0.55 | 0.44 |
| Winner per object (channel) | 0.65 | 0.39 | 0.84 | 0.76 |
| Wired per action | 0.67 | 0.73 | 0.88 | 0.76 |

Competition over whole frames fails; per object it nearly matches wiring, except on catch. In the
agent, whole-frame competition scored 0.37 (wired: 0.72).

## Cell ablations [#ablation]

Same measure, wired routing, one mechanism removed:

| Removed | forage | catch | chase | avoid |
|---|---|---|---|---|
| Nothing | 0.67 | 0.73 | 0.88 | 0.76 |
| Surprise pooling | 0.73 | 0.53 | 0.63 | 0.60 |
| Bias | 0.59 | 0.43 | 0.78 | 0.66 |
| Bound | 0.64 | 0.58 | 0.82 | 0.70 |
| Branches (K 1) | 0.65 | 0.71 | 0.87 | 0.75 |
| Branch signs (all positive) | 0.68 | 0.73 | 0.88 | 0.77 |
| Leak | 0.69 | 0.74 | 0.88 | 0.77 |
| Power memory `q` | 0.63 | 0.72 | 0.87 | 0.76 |

Once pools specialize, the bounded single-branch cell does as well as four branches: routing
between pools and branches inside a cell do the same job.

## Limits [#limits]

- A reward must be visible in the frame it arrives with.
- Value and reward maps read the whole frame from every position: their index grows with the
  square of the pixel count (120 pixels: 0.1 M entries; 1920: 29 M). Fine here, not for scaling.

## Reproduce [#reproduce]

| Part | Command | Output |
|---|---|---|
| Scores | `python scripts/suite.py objects` | `results/agent/objects.json` |
| Selection | `python scripts/suite.py select` (now 5 seeds, wide traits) | `results/agent/select-before-spread.json`, `slots.json` |
| Routing, ablations | `python scripts/mixture.py` | `results/estimator/mixture.json` |

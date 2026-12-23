---
title: Introduction
description: "The goal of model-arlu, how the model is built, where it stands, and what comes next."
---

# Introduction

**Goal:** one simple learning cell and one strategy for growing and selecting circuits, applied to any
problem, with no architecture designed in advance.

Networks are usually designed first and trained second. Here cells are wired at random into small
circuits, many circuits learn side by side from the same experience, and the ones that predict best
speak for the group. What they compute matters; matching biology does not.

## Current direction: one model for many domains [#direction]

Since 2026-12-16 the work has centered on a [medium](/models/medium) of cells that learn from the next frame alone. Its
latest form, the [flow medium](/models/flow), runs on any graph whose nodes have positions.

| Question | Result, 2026-12-23 |
|---|---|
| Can one local model run in many domains? | Yes, twelve: shapes, graphs, video, digits, spoken digits, citations, three memory puzzles, two tasks in turn, two lookup puzzles |
| With one configuration? | Yes, since [readers](/models/flow#readers) and a [match](/models/flow#matching) answer for the nodes: digits 0.91, spoken digits 0.98, citations 0.77. Before that, a domain it had never seen went badly: 0.29 ([study](/studies/cell/frozen)) |
| Can it size itself? | Yes, its levels and memory: a part stays only if it [pays twice](/plan#step3) |
| What is missing? | Long forecasts, looking things up while forecasting, acting |

## The model in four levels [#levels]

| Level | What it is | What it adds |
|---|---|---|
| [Cell](/models/cell) | One weighted sum with a bounded output | Learns toward a target, and notices when it is surprised |
| [Circuit](/models/circuit) | 12 cells wired at random | Logic, state, and memory |
| [Population](/models/population) | Many members that all learn; the most accurate answers | Reliability, specialization, building on what is known |
| [Agent](/models/agent) | Several populations, each with its own question | Predicts, values, acts |

## Where it stands [#status]

The circuit direction, as of 2026-12-14.

| Question | Result |
|---|---|
| Can random circuits learn logic, state, and delay? | Yes: 98% of starts on twelve puzzles with one recipe, 89% for a single circuit ([study](/studies/circuit/rules)) |
| Can a population build on what it learned? | Yes: new circuits read frozen ones. Six levels of skills, 93% passed at the top against 26% ([study](/studies/population/skills)) |
| Can it find states it never sees? | Yes, when several questions share answers: 6 hidden states, 93% against 1% ([study](/studies/population/questions)) |
| Can they learn to act from reward alone? | All 14 tiny worlds, with the same module that predicts ([study](/studies/population/module)) and [curiosity](/studies/agent/curiosity) |
| Can groups split up work without labels? | Yes: three actions in the world, exactly three pools ([study](/studies/population/pools/recruiting)) |
| Can an agent plan with what it learned? | Four small games at 0.88 of a hand-written policy ([agent](/models/agent)) |
| Can one population of circuits replace that agent's world model? | Not yet: level in two games, behind in two ([study](/studies/population/prune#agent)) |

## Principles [#principles]

| Principle | Meaning |
|---|---|
| Capability over fidelity | A mechanism is judged by accuracy, generalization, scaling, and adaptation |
| No hand-made architecture | Choices become random draws within bounds, then selection |
| Learn from the present | No stored experience, no replay |
| Any units | Every signal is scaled automatically, rewards included |
| Local rules at every scale | Cells, circuits, and populations are corrected and selected by their own errors |
| Few rules | When two options tie, the simpler one wins |
| Failures are results | They are recorded, not tuned away |

## What comes next [#next]

The next iteration: **keep** samples and copies, **learn** features and how to combine them, **grow** only what pays. Steps
and how each is judged: [plan](/plan).

## Find your way [#map]

| Page | Contents |
|---|---|
| [Plan](/plan) | The next iteration, step by step |
| [Principles](/principles) | The findings distilled: one pattern at every level, eight principles |
| [Models](/models) | The four levels, shared rules, decisions |
| [Ideas](/archive/ideas) | Promising ideas to reconsider, and those that are closed |
| [Studies](/studies) | Experiments by level, with results |
| [Dashboards](/dashboards) | Watch a cell, a circuit, or a population learn |
| [Guide](/guide) | Commands, code map, how to record a study |
| [Archive](/archive) | The single-neuron models (v0 to v3), their studies, and early background |

## Words [#words]

| Word | Meaning |
|---|---|
| Estimate, target | What a cell says; what it should have said |
| Surprise | An error much larger than usual for that cell |
| Pool | One kind of cell repeated at every place of a frame |
| Member | A circuit or pool within a population |
| Trait | A setting drawn at random for each member, such as its learning rate |
| R² | Share of the variation predicted: 1 is perfect, 0 no better than the average |

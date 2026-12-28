---
title: Introduction
description: "The goal of model-arlu, how the model is built, where it stands, and what comes next."
---

# Introduction

**Goal:** find out how far one kind of node gets when it learns only from its own error, one step at a time, and what it
must remember to do without backprop through rounds and time.

The node is designed by hand; how many levels, copies and rounds it uses is not: it adds parts that pay. What it computes
matters; matching biology does not.

## Current direction: the unit [#direction]

Every problem is a graph, and every place in it runs the same node, [the unit](/models/unit). **Start with the [overview](/overview).**

| Question | Result, 2026-12-24 |
|---|---|
| Can one local model run in many domains? | Yes. The unit: shapes, graphs, video, 14 puzzles, 4 memory tasks. An earlier model also ran digits, spoken digits and citations with [readers](/models/flow#readers) and a [match](/models/flow#matching) |
| With one setting? | Yes, but shapes lose 0.02 to 0.05: scenes and puzzles want [different learning steps](/archive/unit-plan#step) |
| Can it size itself? | Mostly: a part stays only if it [pays twice](/archive/unit-plan#step3), but it can come [late](/models/unit#late) |
| What is missing? | Acting, quick growth, long forecasts, one learning rule for all, speed |

## Earlier direction: circuits in four levels [#levels]

Until 2026-12-14: cells wired at random into small circuits, many learning side by side, the best ones answering.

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
| Size is grown, not set | A part stays only if it pays; the node itself is designed |
| Practice from memory | Stored experience is allowed since 2026-12-28; the earlier rule against it cost [most of the speed](/models/mind#difference) |
| Adapters are free | What is general is the model. How a problem becomes inputs may differ per problem |
| Any units | Every signal is scaled automatically, rewards included |
| Local rules at every scale | Cells, circuits, and populations are corrected and selected by their own errors |
| Few rules | When two options tie, the simpler one wins |
| Failures are results | They are recorded, not tuned away |

## What comes next [#next]

[The mind](/models/mind) learns to act, from tiny worlds to Atari. Next: more of Atari, and one model for scenes, puzzles and acting ([plan](/plan)).

## Find your way [#map]

| Page | Contents |
|---|---|
| [Overview](/overview) | The model today: components, scores, weaknesses, next steps |
| [Plan](/plan) | What comes next, step by step |
| [Theory](/theory) | What nodes must remember and say, and which of our rules limit them |
| [Principles](/principles) | The findings distilled: one pattern at every level, eight principles |
| [Models](/models) | The unit, the four levels, shared rules, decisions |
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

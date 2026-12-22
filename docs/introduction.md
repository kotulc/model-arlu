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

## Current direction: the medium [#direction]

Since 2026-12-16 the work has centered on a grid of cells as an adaptive [medium](/models/medium): activity flows
from cell to cell along learned, direction-tagged links, and the links learn from the next frame alone
([grid study](/studies/cell/grid)).

| Question | Result, 2026-12-20 |
|---|---|
| Can a medium learn to forecast a moving ball? | Yes: near AUC h8 0.79, leaning ahead (+0.68), in seconds, across nine worlds |
| Can it take a control signal? | Yes: mode offsets on the links; next step exact, h4 0.90 → 0.96 |
| Can it act? | It plans catches at 95 % when told which activity is its own; it can't yet tell own from world itself |
| What is missing? | Interaction between streams, reward as a learned signal, speed |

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

| Step | Why |
|---|---|
| Refine and distill the medium's working concepts | Settle what the base model is before adding to it |
| Interaction in the medium: co-activity terms | Streams that only add can't meet: no catches, collisions or bounces ([next](/studies/cell/grid#next)) |
| Reward as a signal the cells learn to predict | Acting by rollout with a goal from the world, not from the design |
| Speed in the medium | Activity moves one pixel a step; slowing and fast balls escape it |
| Larger environments | Atari-like games are the long-term benchmark |

## Find your way [#map]

| Page | Contents |
|---|---|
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

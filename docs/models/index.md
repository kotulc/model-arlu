---
title: Models
description: "The unit, the current model, and the earlier ones: cell, circuit, population, agent, and the models for moving scenes. The rules they share, and the decisions that still hold."
---

# Models

**Two current models:** [the mind](/models/mind) learns to act, [the unit](/models/unit) does scenes and puzzles. The others came before them.

| Level | What it is | Adds | Status |
|---|---|---|---|
| [The mind](/models/mind) | A layer of weights that practices from memory and grows deeper inputs where it keeps failing, behind small adapters | Acting, from tiny worlds to Atari | **Current** |
| [The unit](/models/unit) | One kind of node: it moves values, makes its own, looks others up and doubts itself | Scenes, puzzles and memory with one recipe | **Current** |
| [Flow medium](/models/flow) | The space-time medium on any graph, with levels and memory added where they pay, and readers that answer questions | One configuration for twelve domains, from shapes to spoken digits | Earlier; now in the unit, except readers |
| [Space-time medium](/models/spacetime) | A grid of cells sharing two weight maps; values move by learned shares, after cells hear each other | Moving whole objects from recent change alone | Earlier |
| [Medium](/models/medium) | A grid of cells with own links; activity flows, tagged by its recent moves | Forecasting moving signals from the next frame alone | Earlier |
| [Cell](/models/cell) | One weighted sum, a bias, a bounded output | Learning toward a target; surprise | Settled |
| [Circuit](/models/circuit) | 12 cells wired at random | Logic, state, memory | Working |
| [Population](/models/population) | Many members asked the same question; the most accurate answers | Reliability, specialization, building on what is known | Working; two kinds to unite |
| [Agent](/models/agent) | Several populations with different questions | Predicting, valuing, acting | Two versions to join |

## Rules at every level [#rules]

The findings behind these rules, distilled: [principles](/principles).

| Rule | In practice |
|---|---|
| ~~Learn from the present only~~ | Dropped 2026-12-28: [practice from memory](/models/mind#difference) is what makes acting quick to learn. The unit and earlier models still use every step once |
| Everyone learns, the best answers | Selection decides who speaks, not who learns |
| Draw at random, then select | Wiring and traits are drawn within bounds instead of designed |
| Every signal from −1 to +1 | Scaled by its running range: rewards × 0.01 give the same scores ([study](/studies/agent/act#findings)). One range per kind of signal, or constant inputs have their noise blown up |
| Ties go to the simpler option | A part stays only if removing it costs something |

Automatic scaling is complete only in the circuits that act. `arlu/circuit.py` expects −1 to +1 from its
caller; the planning agent expects pixels from 0 to 1.

## Decisions that hold [#decisions]

| Level | Decision | Date | Evidence |
|---|---|---|---|
| Cell | Target on the estimate; a learned bias; no weight decay | 2026-12-09 | [Target](/archive/studies/competitive-v2#space), [bias](/archive/studies/competitive-bias) |
| Cell | Surprise measured against the cell's own usual error | 2026-12-11 | [Surprise](/studies/cell/surprise#calibrated) |
| Cell | Bounded output | 2026-12-11 | [Layer](/studies/cell/layer#squash) |
| Cell | One weighted sum, no branches | 2026-12-12 | [Ablation](/studies/agent/ablation) |
| Circuit | One broadcast error; delays; truth after a mistake | 2026-12-12 | [Growing](/studies/circuit/grow) |
| Circuit | Errors heard with the sign of use; the least used cell renewed; 12 cells, delays up to 6 | 2026-12-13 | [Rules](/studies/circuit/rules) |
| Circuit | Draw many, all learn, the most accurate answers | 2026-12-13 | [Prune](/studies/population/prune) |
| Population | Fair competition between pools | 2026-12-11 | [Local pools](/studies/population/pools/local) |
| Population | Frozen copies of what worked are read, not copied into recruits | 2026-12-13 | [Skills](/studies/population/skills) |
| Population | Answers are shared between questions; own questions only while wrong | 2026-12-13 | [Questions](/studies/population/questions) |
| Population | Choosers have weights per action | 2026-12-13 | [Module](/studies/population/module) |
| Circuit | Tolerance is an eighth of the truth's typical jump, not set per question | 2026-12-14 | [Tolerance](/studies/circuit/tolerance) |
| Population | The council answers; the leader sets the goal where the truth is a forecast | 2026-12-14 | [Council](/studies/population/council) |
| Population | Circuits hear the world and finished copies, not their leader or the council | 2026-12-14 | [Diversity](/studies/population/diversity#principles) |
| Population | Circuits change, by a cell or as a whole, only when stuck or with copies to build on | 2026-12-14 | [Growth](/studies/population/diversity#rule) |
| Agent | A value is a question like any other | 2026-12-13 | [Module](/studies/population/module) |
| Agent | Curiosity is a question: how much surprise beyond the usual follows? | 2026-12-14 | [Curiosity](/studies/agent/curiosity) |
| Agent | The self is the single most controllable channel | 2026-12-13 | [Agent](/models/agent) |
| All | Signals scaled automatically, rewards included | 2026-12-13 | [Act](/studies/agent/act) |

Earlier models (v0 to v3) and the full decision log are in the [archive](/archive/models).

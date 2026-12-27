---
title: Overview
description: "The model as it is today: what it is, its four components, what each part is for, how it scores, where it is weak, and what comes next."
---

# Overview

The state of the model on 2026-12-24. One kind of node, `scripts/unit.py`, runs moving scenes, puzzles and memory with one setting.
How each part works and was tested: [the unit](/models/unit).

## In short [#short]

- **A problem is a graph.** Every node runs the same small program with the same weights.
- **A node is local.** It sees its neighbors and its own memory, forecasts what it will hold next, and learns from its own error.
- **Reach comes from talking.** Answers that need more than the neighbors take several rounds.
- **It starts nearly empty** and adds a part once that has paid.

## Four components [#components]

| Component | What it does | Learned? |
|---|---|---|
| **Reading and memory** | Fixed summaries of the neighborhood (total, center, spread); recent changes, the last forecast, copies of the past | No |
| **Deciding** | Four decisions, repeated each round | Yes |
| **Learning** | One error for everything, truth × log(forecast) − forecast. It stays in the node, the round and the step it came from | — |
| **Growth** | Tries a part in half of the runs, keeps it if it lowers the error twice in a row. Decides on levels, copies, rounds, making values | By trial |

**The four decisions**

| Decision | Question | Needed for |
|---|---|---|
| Move | Where does my value go, and what does it turn into? | Scenes |
| Match | Which linked node holds what I am looking for? | Look-ups, chains, mazes |
| Make | Should I give an answer of my own? | Puzzles, graphs |
| Doubt | How likely am I wrong? | Stopping, and saying "don't know" |

Nodes always share their graded answer and their doubt. Their plain leading answer follows once the doubt is below 3 %.
The learning rate and growth look at the average error; besides these, only the weights are shared.

## What each part is for [#parts]

The score without the part, next to the full unit. All domains and seeds: [table](/models/unit#off).

| Part | Puzzles and memory | Scenes |
|---|---|---|
| Making | Puzzle answers drop to guessing | Graphs, 8 steps: 0.137 → 0.074. On video it does harm |
| Match | Look-ups 1.00 → 0.51, mazes 0.98 → 0.66 | Shapes and video: no loss |
| Telling and doubt | Majority 0.92 → 0.71, mazes 0.98 → 0.62 | Graphs, 8 steps: 0.103 → 0.081 |
| More rounds | Majority 0.92 → 0.76, mazes 0.98 → 0.72 | Shapes: about −0.02 |
| Levels | Not used | Graphs, 8 steps: 0.103 → 0.083 |
| Copies | Recall 1.00 → 0.50, vote 1.00 → 0.75 | Not used |
| Recent changes | No loss | Shapes, 1 step: 0.76 → 0.70 |

Graphs: 4 seeds. Shapes and video: 1 seed, with the [scene setting](/archive/unit-plan#step).

## How it scores [#scores]

Against the two models it was merged from ([details](/archive/unit-plan#merge)). Puzzles add three [settings](/plan#final) of their own.

| | Before the merge | The unit |
|---|---|---|
| 12 of 14 puzzles | 1.00 | 1.00 |
| Mazes, majority | 0.97, 0.96 | 0.95, 0.98 |
| Hold, delay 5, recall | 0.98, 1.00, 1.00 | 1.00, 1.00, 1.00 |
| First of two tasks kept | 0.99 | 0.84 |
| Shapes, overlap after 1 / 8 steps | 0.754 / 0.290 | 0.731 / 0.246 |
| Graphs, overlap after 1 / 8 steps | 0.387 / 0.077 | 0.396 / 0.075 |

The unit's scores are from the [final check](/plan#final) of 2026-12-27, on the seeds of the [baseline](/plan#baseline): puzzles 3 seeds, mazes and
streams 12, scenes 2. These seeds were also used to choose the new settings. The table of parts above is older, so its full scores differ a little (mazes 0.98, majority 0.92).

## Weaknesses [#weak]

| Weakness | Detail |
|---|---|
| **No learning rule fits both halves** | Scenes want full steps and a constant rate, puzzles gentle steps and a falling one. The common rule costs shapes 0.03 to 0.05 |
| **Growth is late** | On graphs, making pays on all 4 seeds, but is usually [missed](/models/unit#late) in 900 steps |
| **Long video forecasts** | Making values helps or hurts by domain, and only long forecasts show the harm. Growth judges one step ahead |
| Speed | About three times the time of the earlier scene model |
| Forgetting | 0.84 of a first task kept, the earlier model 0.99. All or nothing: 8 of 12 seeds keep it fully, 4 answer [as if the second were asked](/plan#forget) |
| Weights are not shared across domains | One recipe, trained anew for each |
| Not run in it yet | Digits, spoken digits, citations, acting |

## Next steps [#next]

In this order; details and pass marks are in the [plan](/plan).

1. **Reward as a forecast,** then acting in four [tiny worlds](/studies/agent/act#worlds).

Open: [forgetting](/plan#forget), and making values on graphs, which growth finds too late. Waiting: digits, spoken digits, citations, the dashboard (it shows an [earlier model](/dashboards/flow)), more tuning of the learning rate.

---
title: Circuits From Identical Cells
description: "A pool of identical linear cells with no layers, where only the output cells get a target, forms circuits that solve logic puzzles. One broadcast error through fixed random weights is enough: as good as requests from readers, and better on 4-input parity in small pools. Waking cells only while the output stays wrong gives small circuits (XOR: 2 cells instead of 19) and solves deep puzzles more often."
date: 2026-12-12
model: v3
tags: [self-organization, recruitment, depth, circuits]
---

# Circuits from identical cells

Looks for the simplest cell and interaction rule from which circuits grow, instead of fixing the
larger pattern in advance. Script: `scripts/circuits.py`; 20 random starts per condition, 10,000
steps, about a minute per study.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can identical cells without layers form a circuit? | Yes. Two cells learn XOR, which one cell can't |
| What must the other cells be told? | The outputs' error, through fixed random weights, is enough. No cell needs to know who reads it |
| Can cells organize without feedback? | Not for harder puzzles: competition alone never solves 4-input parity or deep XOR |
| How to get small circuits? | Recruit: wake a cell only while the output stays wrong |
| Does recruiting cost accuracy? | Not clearly on flat puzzles; deep ones are solved more often |

## Setup [#setup]

| Part | Form |
|---|---|
| Cell | Bounded linear estimator ([K 1](/models/candidates/estimator)); signals −1 / +1, input noise σ 0.1 |
| Pool | Cells read the inputs and one another, over a few settling passes from rest |
| Target | Output cells only, one per answer |
| Solved | Every noiseless pattern right by a margin of 0.5 |
| Circuit | Cells left after silencing, one by one, each cell the solution survives without |

| Rule for the other cells | What they learn from |
|---|---|
| fixed | Nothing |
| compete | The strongest cell learns +1 for an input, the others −1; nothing from the outputs |
| requests | Their readers' wishes ([depth study](/studies/depth)) |
| feedback | The outputs' errors times fixed random weights |
| recruit | As feedback, but only the output cells start awake; while the output's recent squared error stays above 0.1, a random cell wakes every 250 steps |
| quiet | As recruit, and an output error below 0.3 counts as none (from the [memory study](/studies/circuit-memory)) |

## Puzzles [#puzzles]

Every cell reads every input and cell. Starts solved, and the median circuit, in pools of 32.

| Puzzle | fixed | compete | requests | feedback | recruit | quiet |
|---|---|---|---|---|---|---|
| AND | 100%, 16 | 100%, 8 | 100%, 12 | 100%, 12 | 100%, 2 | 100%, **1** |
| XOR | 70%, 24 | 45%, 19 | 100%, 20 | 100%, 19 | 100%, **2** | 100%, **2** |
| Half adder | 100%, 25 | 85%, 24 | 100%, 22 | 100%, 20 | 100%, 3 | 100%, **2** |
| Choose A or B | 55%, 25 | 10%, 19 | 100%, 19 | 100%, 18 | 100%, **3** | 100%, **3** |
| Parity 3 | 100%, 25 | 0% | 100%, 21 | 100%, 19 | 100%, **3** | 100%, **3** |
| Full adder | 100%, 26 | 75%, 19 | 100%, 24 | 100%, 21 | 100%, 5 | 100%, **3** |
| Parity 4 | 0% | 0% | 90%, 30 | 95%, 27 | 85%, 12 | **100%, 11** |

With 16 cells, 4-input parity is solved in 40% of starts by requests, 85% by feedback, 90% by
recruiting, and 95% by quiet.

## Depth [#depth]

A strip of columns, four cells each: cells read their own and neighbouring columns, the inputs
reach only the first column, and the output sits in the last. Connections run both ways. Starts
solved:

| Puzzle | Columns | fixed | compete | requests | feedback | recruit | quiet |
|---|---|---|---|---|---|---|---|
| XOR | 3 | 40% | 0% | 100% | 90% | 100% | 100% |
| XOR | 6 | 0% | 0% | 70% | 70% | 90% | **95%** |
| Parity 3 | 3 | 25% | 0% | 90% | 95% | 100% | 100% |
| Parity 3 | 6 | 0% | 0% | 55% | 80% | **95%** | **95%** |

Recruiting takes longer: XOR over six columns needs about 5,000 steps against 1,500.

## Limits [#limits]

- 20 starts: differences under about 25 points are uncertain.
- Patterns and targets are static; for memory see [memory circuits](/studies/circuit-memory).
- Awake cells never go back to sleep. Deep strips end with most cells awake (20 of 24), though
  only 13 are needed.
- Waking is random; a cell may wake where it is no use.

## Reproduce [#reproduce]

`python scripts/circuits.py puzzles` and `depth` → `results/estimator/circuits-<study>.json`

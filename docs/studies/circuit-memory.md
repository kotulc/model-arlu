---
title: Memory Circuits From Identical Cells
description: "Pools of identical cells learn to remember when they can read their own last answers. Ignoring small errors lets one cell hold a switch; correcting lessons up to three steps back gives memory of two and three steps (0% to 95-100%); showing the true answer only after a mistake gives flipping (0% to 95-100%) and counting to three (0% to about half). No memory slots or roles are set in advance."
date: 2026-12-12
model: v3
tags: [self-organization, recruitment, memory, circuits]
---

# Memory circuits from identical cells

Extends [circuits](/studies/circuits) to answers that depend on the past. Script:
`scripts/memory.py`; 20 random starts, 20,000 steps. The rules were chosen on one set of starts;
the results below are from a fresh set.

A smaller rule from the [next study](/studies/grow) replaces the ones here.

## Summary [#summary]

| Question | Answer |
|---|---|
| What does memory need? | Cells that read the pool's outputs from the last step; nothing else about structure |
| How does a cell learn to keep what matters later? | It corrects its past lessons with the new error, one, two, and three steps back |
| How does a pool learn to carry a state? | After a wrong answer it reads the true one, so one mistake doesn't spoil the next lesson |
| How big are the circuits? | Small: 1 cell holds a switch, 2 remember one step, about 4 remember two |
| What still fails? | Counting to three: half the starts. Spotting a change: 65–70% with every rule on, 95–100% with fewer |

## Rules [#rules]

Each adds to the one before.

| Rule | What it adds |
|---|---|
| recruit | The output's error, through fixed random weights; cells wake while the output is wrong |
| quiet | An output error below 0.3 counts as none. Otherwise answers slightly past the target keep moving the weights, at the expense of rare cases |
| trace | Each cell keeps its last lesson (what it read and answered) and corrects it with the new error, through its own random weights |
| reach | The same for the last three lessons |
| told | While learning, an output that was wrong reads the true answer as its last one |

## Results [#results]

Starts solved, pools of 32 cells (8 cells). Solved: every step of 32 noiseless sequences right,
with the pool reading its own answers.

| Puzzle | recruit | quiet | trace | reach | told | Circuit (told) |
|---|---|---|---|---|---|---|
| Hold a switch | 90 (100) | 100 (100) | 100 (100) | 100 (100) | **100 (100)** | 2 cells |
| Store a value on command | 100 (100) | 95 (100) | 95 (95) | 95 (70) | **100 (95)** | 5 |
| Input 1 step ago | 15 (5) | 40 (25) | 95 (95) | 95 (100) | **100 (100)** | 2 |
| Input 2 steps ago | 0 (0) | 0 (5) | 0 (15) | 100 (100) | **100 (100)** | 4 |
| Input 3 steps ago | 0 (0) | 0 (0) | 5 (0) | 95 (95) | **95 (100)** | 6 |
| Flip on each pulse | 5 (5) | 0 (15) | 5 (30) | 0 (0) | **95 (100)** | 3 |
| Count to 3 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | **55 (50)** | 11 |
| Spot a change | 70 (55) | **100 (75)** | 95 (95) | 75 (85) | 65 (70) | 6 |

One cell alone holds a switch in every start with "quiet", and never without it.

## Alternatives tried [#alternatives]

On the first set of starts, pools of 32.

| Instead of | Tried | Result |
|---|---|---|
| Three past lessons per cell | One random delay per cell | As good on pure delays (100%), worse on states (store 35% against 60%) |
| | A fading average of past lessons | Fails: two steps 15%, three steps 0% |
| Truth only after a mistake | Always | Store 60% against 90% |
| | Half the time | Counting 15% against 50% |
| | Never | Flipping and counting 0% |
| Tolerance | Learning in proportion to surprise | Worse on holding with one cell (0% against 95%) |

## Limits [#limits]

- 20 starts: differences under about 25 points are uncertain.
- The reach of three steps is set by hand, and each cell keeps that many past lessons.
- "told" needs the truth after each answer. A world model has it (the next frame); other cells may
  not.
- Pools learn one puzzle at a time, with a target at every step.

## Reproduce [#reproduce]

`python scripts/memory.py` → `results/estimator/memory.json`

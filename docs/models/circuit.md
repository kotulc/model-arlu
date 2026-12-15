---
title: Circuit
description: "A few cells wired at random that answer one question together. Every cell hears the same error in the direction that helps, delays give memory, and cells that aren't used are renewed."
level: Circuit
---

# Circuit

A circuit is 12 [cells](/models/cell) wired at random that together answer one question, such as
"what will this pixel be?" It has no layers and no assigned roles. On its own it is unreliable: a
[population](/models/population) of them is what makes the result dependable.

| At a glance | |
|---|---|
| Reads | The frame, its own other cells, and its memory of the last step |
| Learns from | One error, broadcast to every cell |
| Adds to the cell | Logic, state, and memory |
| Solves | 89% of starts on twelve puzzles alone; 98% as a population pruned to four ([study](/studies/circuit/rules#results)) |

## One step [#step]

| Order | What happens |
|---|---|
| 1 | Cells read the frame, the memory, and each other, over four settling passes |
| 2 | Cell 0 gives the answer |
| 3 | The true answer arrives. Cell 0 is corrected by its error |
| 4 | The other cells hear the same error, reversed if the output's weight on them is negative |
| 5 | A cell with a delay also corrects what it did 1 to 6 steps ago |
| 6 | The frame and outputs become the memory; a wrong answer is replaced by the true one |
| 7 | Every 250 steps, if the circuit is wrong and [stuck, or has copies to build on](/studies/population/diversity#rule), the cell the output uses least starts anew |

## Rules [#rules]

| Rule | Why | Evidence |
|---|---|---|
| One broadcast error, with the **sign of use** | A cell moves the way that helps. Passing full errors back through weights and time was no better | [Rules](/studies/circuit/rules) |
| **Renewal** of the least used cell | A badly drawn circuit repairs itself instead of getting stuck | [Rules](/studies/circuit/rules) |
| A random delay per cell | Memory of more than one step: without it, 2 and 3 steps ago are never solved | [Ablation](/studies/circuit/grow#ablation) |
| Truth after a mistake | Flipping and counting fail without it | [Ablation](/studies/circuit/grow#ablation) |
| Small errors count as none: below an eighth of the truth's typical jump | Stored values hold still; one rule for on/off and graded answers | [Memory](/studies/circuit/memory#alternatives), [tolerance](/studies/circuit/tolerance) |

On a grid, every cell is repeated at every pixel with the same weights and reads 3 × 3 patches.

## Random traits [#traits]

Drawn per circuit, where problems want different values ([which ones](/studies/population/module#principles)).

| Trait | Bounds |
|---|---|
| Learning rate | 0.35–1.0 |
| Tolerance | 0.8–1.6 × an eighth of the truth's typical jump: 0.25 for on/off answers |
| Separate weights per action | A coin flip; always, if the answers are used to choose |

The same for all: 12 cells, delays up to 6 steps, 75% of cells read the memory, first weights spread by 0.5.

## Other ways to set a hidden cell's target [#targets]

A broadcast error is the simplest of three rules that work.

| Rule | A hidden cell learns from | State |
|---|---|---|
| **Broadcast** | The output's error with the sign of use | Current |
| Wishes | What its readers asked for: error × weight / (weight² + 1), added up | Best in narrow stacks of layers: 0.54 → 0.85 ([depth](/studies/circuit/depth)). Untested in current circuits |
| Waking on demand | Broadcast, but cells stay asleep until the answer is wrong for a while | Smallest circuits: XOR with 2 cells; parity 4 in 90% of starts ([growing](/studies/circuit/grow)). Replaced by pruning, which needs fewer rules |

A wish, by example: cell A says 0.8, the truth is 1.0, and A reads B with weight 2. A asks B to
change by 0.2 × 2 / 5 = +0.08, so B's target is its own output plus 0.08.

## Weak points [#weak]

| Weak point | Evidence |
|---|---|
| Hidden states of 4 or more values | 8% alone. Solved by [several questions](/studies/population/questions) |
| Features several inputs wide, long delays | Parity 4 51%, 5 steps ago 62% alone; 100% as a population |
| Forgets | Nothing in a circuit protects what it learned; its population [keeps copies](/studies/population/skills) |
| Reach on grids | 3 × 3, set by hand |

## Code [#code]

| File | Role |
|---|---|
| `arlu/circuit.py` | The circuit and its [population](/models/population), for predicting and acting |
| `arlu/grid.py` | The same for many populations on frames at once, on the GPU |
| `scripts/crowd.py`, `fast.py`, `actors.py` | Earlier versions, kept for the studies that used them |
| `archive/arlu/stack.py` | Layers whose targets come from wishes (archived) |

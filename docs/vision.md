---
title: Vision
description: "A cellular automaton that learns: many copies of one minimal cell, each seeing only its neighbors and its own past, each learning from its own error. What the cell may do, what must come from cells working together, and how we tell."
---

# Vision

**A cellular automaton that learns.** Many copies of one minimal cell. Each sees only its neighbors and its own past, and learns from its own error.
What a single cell can't do should come from how cells interact.

**Goal: the smallest cell from which that works**, quickly and in many domains.

## Why cellular automata [#why]

In a cellular automaton every place runs the same simple rule on what its neighbors show. Rich patterns come out that the rule nowhere mentions.

| | Classic automaton | [Neural automaton](https://distill.pub/2020/growing-ca) | **Ours** |
|---|---|---|---|
| The rule | Written by hand | Learned | Learned |
| Taught by | — | An error sent back through all rounds, before use | **Each cell's own error, while it lives** |
| What a cell keeps | Its state | Its state | Its state and memories of its past |
| Structure | Fixed | Fixed | **Grows where errors persist** |

What we take from it: **one rule everywhere, local contact, many rounds, and all of it in parallel.**

## The cell [#cell]

| | A cell may | It may not |
|---|---|---|
| **See** | Its neighbors' last state, its own memory, the reward | The whole, or a cell far away |
| **Hold** | A small state, and some of its past | A map of the problem |
| **Say** | What it expects next, and how sure it is | A different message for each listener |
| **Learn** | From the gap between what it expected and what came | From an error sent back through other cells or rounds |
| **Grow** | A new link or cell where its error persists; drop those that don't pay | Follow a plan of the whole |

Shared by all cells: the rule and the reward. Adapters between the world and the cells are free.

**What goes into the cell:** only what cells together can't produce without it. Everything else must come from interaction.

## When something counts as emergent [#emergent]

The word is easy to claim, so it has to pass all three:

| Test | Question |
|---|---|
| **Not in the rule** | Does nothing in the cell or the adapter name the ability? |
| **Not in one cell** | Does it disappear when cells stop talking, with everything else unchanged? |
| **Not tied to a size or place** | Does it hold on a larger world, or elsewhere in it, without new learning? |

## Where we stand [#today]

Neither current model is there yet. Each has the half that the other lacks.

| | [Unit](/models/unit) | [Mind](/models/mind) |
|---|---|---|
| One rule at every place | **Yes** | No: one learner reads everything |
| Local contact, many rounds | **Yes** | No |
| Learns from its own error | **Yes** | **Yes** |
| Learns fast from one life | No | **Yes**, by practicing from memory |
| Grows where errors persist | By trial, slowly | **Yes**, a new input from two |
| Acts | In four planned tiny worlds | **In all 14, small games and Atari** |

**What already speaks for it:** in the unit, one rule learned on short chains answers [longer ones than any it saw](/principles#unit), with 1.00.

**What shows the need:** on Atari the mind's grown inputs [did not replace hand-made distances](/models/mind#atari-inputs). Each was tied to one spot of the screen, so
"ball just left of the paddle" had to be learned anew at every place. A rule shared by all places would learn it once.

## The next test [#next]

**Put the mind's learning into cells that share one rule.** One cell per place, seeing only what is there and what its neighbors said, practicing from memory.

| Step | Passes if |
|---|---|
| 1. Small games, given only what is where, no distances | As good as the mind with hand-made distances (0.78 over five games) |
| 2. The same with cells that don't talk | Clearly worse; otherwise talking did nothing |
| 3. A larger field, without new learning | Most of the score stays |
| 4. Atari from places alone | As good as with hand-made distances |

**If step 1 fails** with a few rounds and a small state, the question is what the cell lacks. That is the way to find the smallest one.

**The hard part is known:** acting needs one decision from many cells, and reward tells none of them who earned it.

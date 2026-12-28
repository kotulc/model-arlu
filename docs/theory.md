---
title: Theory
description: "What a node must remember and say, how fast answers can travel, and how large a learning step should be: a few laws, each with a small check, and which of our own rules hold the unit back."
---

# Theory

From 2026-12-26. The goal asks what a node must remember to do without backprop through rounds and time. This page collects what
can be said with a little mathematics. Each claim has a check of seconds to minutes in `scripts/theory.py`; only the
[tally](#tally) has been tested in [the unit](/models/unit) so far.

## In short [#short]

| Question | Answer |
|---|---|
| Does teaching every round locally cost accuracy? | Not by itself. It is as good as possible **if what nodes pass on holds all the evidence** |
| What must a node say? | More than its answer: also how much evidence is behind it. **This is our most limiting rule** |
| What must it remember between rounds? | One thing: what it said the round before the last |
| How fast can an answer travel? | One link a round over fixed links; far faster over levels, or if nodes pass on where to look |
| How large should a learning step be? | Full for exact lessons, ever smaller for noisy ones. Two learners side by side can find out which here, but [failed in the unit](/archive/growth-plan#twin) |

## Two kinds of question [#kinds]

| Kind | Examples | Hearing the same thing twice | Needs |
|---|---|---|---|
| **Is there any?** | Mazes, chains, look-ups, the largest | Harmless | Enough rounds |
| **How many?** | Majority, counting, averages | Counts it twice | A way to remove echoes |

This fits the [ablations](/models/unit#off): without the memory of the round before last, majority falls from 0.92 to 0.81, chains stay
at 1.00, and mazes lose little (one seed of three fell to 0.89).

## Removing echoes: one round of memory [#echo]

Let b(t) be the sum of all values within t links of a node. On any tree

> **b(t+1) = sum of the neighbors' b(t) − (links − 1) × b(t−1)**

*Why:* a node further away than t − 1 is heard from one neighbor only. A nearer one is heard from every neighbor, so it is counted
"links" times, once too often for each link but one. What to take off is exactly what the node itself said the round before last.

| Check | Result |
|---|---|
| Random tree, 60 nodes, 8 rounds | No miscount |
| Ring of 15 | No miscount until the ring closes, after round 7 |
| Grid of 7 × 7 | Miscounts from round 2 on, and they grow about threefold a round |

On graphs with loops two exact ways remain, both checked on an 8 × 8 grid: count **by direction** (rows, then columns; 14 rounds), or up
and down a **tree of clusters** (6 rounds). The unit's levels are such a tree.

Averages need no exact count, and one round of memory helps there on any graph: plain averaging spreads like heat, with memory it
travels like a wave.

| Nodes on a ring | 15 | 63 | 255 |
|---|---|---|---|
| Rounds, averaging | 63 | 1,112 | 18,228 |
| **Rounds, remembering one round** | 17 | 76 | **342** |

This is known: *second-order gossip* or [Chebyshev acceleration](https://arxiv.org/pdf/1805.08531), and echoes are what
[non-backtracking networks](https://arxiv.org/pdf/2310.07430) avoid. What it adds here is the reason why the unit remembers the round before last.

## Say the evidence, not only the answer [#evidence]

If what a node passes on holds everything about the answer that it has heard, then the best answer in the next round follows from
what it hears. So teaching each round by itself loses nothing. That is what the [ring](/studies/cell/composition#ceiling) shows: with a rule per round and one
round of memory, local teaching reaches the best possible score in **every** round.

An answer holds that much only if everyone has the same amount of evidence. "70% sure" can come from 3 votes or from 15. On a ring
all nodes have heard equally many, and the round tells how many. On a tree they haven't.

**Majority on a tree of 31 nodes**, every round taught the truth, one network per round, answers after 10 rounds:

| What nodes pass on | Score, each seed |
|---|---|
| Only their answer | 0.85 |
| Also two free numbers, never taught | 0.86, 0.86, 0.86 |
| Free numbers, taught by the error one round later | 0.92, 0.91, 0.91 |
| Free numbers, taught by the errors of all later rounds | 0.99, 0.92 |
| **Also an exact tally: the sum, and how many counted** | **1.00, 1.00** |

- **An exact tally solves it without any error traveling between rounds.** The tally is not learned; it is kept, like copies.
- If nodes must find out by themselves what to say, errors have to travel. One round back gives a good part of the gain; all
  rounds back varies a lot between seeds.
- On the ring, what is missing for one shared rule is the round: 0.958 without it, 0.983 when told, 1.00 when nodes
  pass on their count (2 seeds; the last one starts one round ahead).

**A prediction that failed:** loops should break majority on a 5 × 5 torus. They don't: 1.00 with and without memory, only later
without (0.967 against 0.993 after 4 rounds). Answers mix fast there, and learned weights damp the echoes that exact counting blows up.

### In the unit [#tally]

`--tally 1`, on trial by default: nodes also pass on a sum of what they were shown and how many nodes it covers, echoes removed by the law above.
Nothing in it is learned. 1,500 steps, 2 new seeds:

| Puzzle | Without | With |
|---|---|---|
| Majority on a tree of 31 | 0.67, 0.70 | **0.96, 0.95** |
| Majority on a ring of 15 | 0.82, 0.76 | **0.97, 0.98** |
| **Mazes** (many loops) | 0.85, 0.94 | **0.66, 0.65** |

**It does harm on mazes,** where the exact count blows up, as the law says. So it is now a part on trial: [results](/archive/growth-plan#first).

The tally is made for counting, so a gain on majority is what it should bring. The finding is that a fixed message closes the gap
that learning with local errors left open.

## How far and how much [#routing]

| Law | Consequence |
|---|---|
| Over fixed links an answer moves one link a round | Rounds grow with the graph's width: √N on a grid of N nodes, N on a chain |
| Levels shorten the way | Up and down a tree of clusters: about 2 log N rounds, for a third more nodes on a grid |
| Nodes that also pass on **where** the found node points double their reach each round | A chain of 64: 7 rounds instead of 63 |
| Across a border of c links, no more than c × rounds × (numbers a node says) can pass | Levels carry a summary far, not many separate things: they widen the reach, not the road |

The last one is the [bottleneck](https://arxiv.org/pdf/2006.05205) known from graph networks. It gives growth a hint without trials: rounds and levels pay when the answer is
further away than the rounds reach, more numbers per message when much must cross a narrow place.

## Timing: what a moving value must remember [#phase]

A value that moves by a fraction of a pixel jumps now and then ([why long forecasts fail](/archive/unit-plan#drift)). Share of the jumps an ideal forecast
foresees, one direction, speeds and phases drawn evenly:

| Memory | 6 steps | 16 steps | 64 steps |
|---|---|---|---|
| The last jumps, all of them | 0.76 | 0.90 | Not run |
| **Three numbers:** mean jump, steps since the last jump, steps since the last pause | 0.75 | 0.85 | 0.90 |

So a record of six moves can't time jumps, however well it is learned; the memory is the limit, not the rule. A few running numbers that
a value carries along reach further than a record of six, at half its size.

## How large a step [#gain]

Scenes want full steps, puzzles falling ones ([tests](/archive/unit-plan#step)). That is what theory expects: if lessons are **exact**, a full step
gets closer each time, and a smaller one only loses time. If they are **noisy**, a full step keeps jumping, and only averaging
gets there. A falling rate can't come back when the world changes.

**Two learners side by side:** one takes full steps, the other is the running mean of where the first has been. The mean answers. When the
fast one errs less *on the same steps*, the world has changed, and the mean starts over from it.

Error left in the weights of a linear cell, 20 inputs; all weights change halfway:

| Rule | Exact: before / 200 steps after / end | Noisy: before / 200 steps after / end |
|---|---|---|
| Full step | 0 / 0.00004 / 0 | 0.45 / 0.51 / 0.50 |
| Falling | 0 / **1.4** / 0.08 | **0.008** / **1.4** / 0.08 |
| Step set by how alike the last lessons are | 0 / 0.0004 / 0 | 0.11 / 0.12 / 0.13 |
| **Two learners** | 0 / 0.0007 / 0 | **0.010 / 0.13 / 0.011** |

**In the unit it failed** (2026-12-27): in the version tested, where the better learner hands its weights over and sets the rate, one maze seed in
four ended at 0.63, and a first task did not come back after a short refresher. [Results](/archive/growth-plan#twin).

It is the same principle as [growth](/archive/growth-plan#growth): compare on the same step. The unit already keeps such a mean (`--slow`), but only puzzles
answer with it. Related: [step sizes from the variance of lessons](https://arxiv.org/pdf/1206.1106).

**Which inputs should move** is a second question, apart from how large the step is. When a new task comes, the error could be mended on any input in use. Mending it
on inputs that were taught nothing yet costs the old task nothing, as they were silent in it. So [the step keeps its size](/archive/growth-plan#keep) and goes to the least
taught. Shrinking the step instead, input by input, also protects the old, but then hard tasks are never learned.

## Which of our rules limit us [#limits]

| Rule | Limits us? | Proposal |
|---|---|---|
| **Nodes say only their answer, shares and doubt** | **Yes, most, for counting.** 0.85 against 1.00 on the tree; in the unit 0.69 against 0.95 | Also say a tally: how much, and how many counted |
| No error travels between rounds | Only for what nodes must find out to say | Keep it. If tallies aren't enough, allow **one** round back |
| One rule for all rounds | A little: 0.96 against 1.00 on the ring | Keep: it is why short chains teach long ones. A tally tells the round too |
| No levels on graphs without positions | Yes, for far answers: puzzles always have one level | Clusters from links instead of positions |
| A match only looks at linked nodes | Yes, on long chains | Let nodes pass on where they looked |
| Learn from the present only, no replay | **Yes, for acting** ([evidence](/models/mind#difference)) | Dropped 2026-12-28 |
| The same weights everywhere | Not shown to | Keep |

## What to try in the unit [#next]

| # | Test | Passes if |
|---|---|---|
| 1 | **Tally as a part on trial** ([first results](/archive/growth-plan#first)): all puzzles at full length, then scenes | Majority at 0.97 on ring and tree; nothing else loses 0.02 |
| 2 | ~~**Two learners** instead of the falling rate~~ Tried and [rejected](/archive/growth-plan#twin) | Shapes within 0.02 of the full step **and** majority at 0.92, with one setting; the first of two tasks kept no worse |
| 3 | **Three running numbers** instead of the record of moves | Way covered with fractional motion above 0.70 |
| 4 | Pointers, levels from links | Later: today's puzzles are too small to need them |

## Limits of this page [#caveats]

- Checks are small, with one to three seeds, on made-up problems. The networks in them are taught by Adam, not by the unit's rule.
- The exact tally blows up on graphs with loops. There it needs damping, directions, or levels; which one is open.
- A tally is right for votes that count alike. For evidence of unequal worth the numbers to add up are log odds, and who tells a node its own worth is open.

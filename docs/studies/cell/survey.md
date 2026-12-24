---
title: Smallest unit
description: "Which parts one shared, locally taught unit needs for which kind of problem: sixteen tiny problems, parts switched on one at a time, and controls for what has to be learned."
date: 2026-12-23
level: [Cell, Circuit]
tags: [survey, local, memory, composition]
---

# The smallest unit that learns locally

Which problems can units solve when each learns only from its neighbours and its own targets, and which parts do they
need? One bare unit, shared by all nodes of a small graph, whose parts switch on by letter. Code: `scripts/survey.py`.

## Summary [#summary]

| Need | Smallest part that meets it | Must it be learned? |
|---|---|---|
| Combine neighbours | Read them, random features, a taught answer | Only the answer |
| Motion, counting | Keep the own last answer and input | No |
| A source that changes | Match: choose a neighbour by content | Yes |
| A source that is always the same | One weight per neighbour | Yes |
| Memory | Copying nodes wired at random, and a choice among them | Only the choice |
| Two steps of reasoning | A one-step question for every node | Yes |
| News from several hops away | Rounds, and hidden signals taught one hop back | Yes, both signal and answer |

- **Missing questions, not local learning, were the limit:** without them, backprop through all rounds and steps fails too.
- **Memory needs no learning in the copies;** two-step lookup does need its nodes to learn.

## Results [#results]

Share of right answers on 400 new examples, balanced over the answers, on the unit's own answers. Chance is 0.50, and 0.25
for lookups; motion is scored by overlap.

### Parts [#parts]

Local learning, 600 steps, 3 rounds, 2 seeds. "Without" removes one part from the full unit (rounds, keep, match,
hidden signals).

| Problem | Bare | Full | Without the part that matters |
|---|---|---|---|
| XOR of two neighbours | 1.00 | 1.00 | |
| Next state of rule 110 | 1.00 | 1.00 | |
| Moving object | 0.35 | 1.00 | Keep: 0.21 |
| Odd number of presses | 0.54 | 1.00 | Keep: 0.88 |
| Lookup by key | 0.47 | 1.00 | Match: 0.46 |
| Reachable cells, 5x5 maze | 0.62 | 0.80 | Rounds: 0.62; hidden signals: 0.71 |
| Majority on a ring of 15 | 0.70 | 0.80 | Rounds: 0.70; hidden signals: 0.78 |

### A question for every node [#questions]

The same problem, taught at the last node only, or with a one-step question for every node (for example, what the left
neighbour showed a step ago). 3 seeds; delay 6: 2 seeds per wiring.

| Problem | Last node only: local / backprop | Own questions: local / backprop |
|---|---|---|
| Two-step lookup | 0.50 / 0.51 | 1.00 / 0.87 |
| Input 5 steps ago, nodes in a row | 0.50 / 0.50 | 1.00 / 1.00 |
| Input 6 steps ago, 16 spares wired at random, wirings 0 to 2 | 0.50 / 0.50 | 1.00 / 1.00 |
| The same, wiring 3 (no chain long enough) | 0.50 / 0.50 | 0.50 / 0.50 |

- **Not the amount of teaching:** two-step lookup keeps 0.99 with 5 examples a step instead of 32, and without own questions
  reaches 0.57 with 224.
- **Holding a cue:** one spare asked what the cue last showed gives 1.00 at waits up to 44 steps, trained on up to 11.
  Fading traces need no such question, but fall to 0.80 to 0.96 at the longer waits.

### What has to be learned [#learned]

| Control | Result | Seeds |
|---|---|---|
| Spares taught by the truth, by what is at hand, or hard-wired copies | 1.00 all three (row, holding, delay 6) | 3 |
| Weight per neighbour instead of match, on spares | 1.00 | 3 |
| Weight per neighbour instead of match, on lookup | 0.45 | 3 |
| Features kept random: XOR, rule 110, motion, presses, both lookups | 1.00, as when learned | 3 |

Spreading problems are the exception (5 rounds, 800 steps, 4 seeds):

| Features and hidden signals | Maze | Majority |
|---|---|---|
| Learned | 0.92 | 0.88 |
| Random | 0.74 | 0.82 |
| Learned features, no hidden signals | 0.73 | 0.80 |

### Local against backprop [#credit]

Trained on 5x5 mazes and rings of 15 with 5 rounds; the larger test uses 9x9, 27 and 20 more rounds. 4 seeds.

| Errors | Maze: same size / larger | Majority: same size / larger |
|---|---|---|
| Local, every round taught | 0.92 / 0.77 | 0.88 / 0.84 |
| Backprop, last round taught | 0.94 / 0.67 | 0.88 / 0.74 |
| Backprop, every round taught | 0.93 / 0.89 | 0.88 / 0.87 |

Teaching every round helps a rule last beyond its training size. Cutting the error costs little at the trained size, and
0.12 on larger mazes.

## Limits [#limits]

| Limit | Detail |
|---|---|
| Toy scale | At most 81 nodes; 2 to 4 seeds; one unit size (48 features, 8 hidden signals) |
| Training | Adam on fresh batches, not the delta rule on one stream |
| Questions | Written by hand; for composition, shown on one problem only. Random questions drawn from a pool of 27 also solve it (`scripts/ask.py`) |
| Unstable | Two-step lookup at 600 steps and half the learning rate: 1.00 on one seed, 0.39 on the other |
| Growth | Spares are given at the start here; `scripts/spares.py` adds and drops them |
| Spares | Clean inputs, one spare needed at a time here |
| Real data | Not run on scenes, video or digits |

## Reproduce [#reproduce]

Scores and options are in `results/survey/`. Each run is its own process, 6 at once (`--jobs`).

| Table | Command |
|---|---|
| Parts | `python scripts/survey.py --problems logic rule move toggle match reach majority --parts - rkmh kmh rmh rkh rkm` |
| Questions | `python scripts/survey.py --problems chase asked row line --parts rkm --modes local bp --seeds 3 --steps 1000 --lr 0.02` |
| Random wiring | `python scripts/survey.py --problems spare0 spare --parts km --modes local bp --delay 6 --steps 400 --lr 0.02 --wire 0` |
| Amount of teaching | `python scripts/survey.py --problems asked --parts rkm --runs 5 --seeds 3 --steps 1000 --lr 0.02` (`chase`: `--runs 224`) |
| Holding | `python scripts/survey.py --problems recall held --parts k t kt --seeds 3 --steps 400 --long 44` |
| Teachers | `python scripts/survey.py --problems line held --parts k --teacher copy --long 44 --seeds 3 --steps 400 --lr 0.02` |
| Weights or match | `python scripts/survey.py --problems match asked --parts rkm rkw --seeds 3 --steps 1000 --lr 0.02` |
| Random features | `python scripts/survey.py --problems reach majority --parts r rh --rounds 5 --steps 800 --seeds 4 --fixed 1` |
| Larger graphs | `python scripts/survey.py --problems reach majority --parts rh --modes local bp bpall --rounds 5 --steps 800 --seeds 4 --big 9 --later 20` |

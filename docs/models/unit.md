---
title: The unit
description: "The current model: one kind of node for moving scenes, puzzles and memory. What a node reads, decides and learns, what growth adds, and what breaks without each part."
level: Cell
---

# The unit

One kind of node, repeated at every place of a graph. It joins an [earlier model](/models/flow) that moves values through
scenes, and the [unit that solves puzzles](/studies/cell/composition#whole). Every node uses the same weights, sees only its neighbors, and
learns from its own error.

Code: `scripts/unit.py`; puzzles: `scripts/riddles.py`.

| At a glance | |
|---|---|
| Runs on | Any graph: nodes with positions, or only links of several kinds |
| Learns from | The next frame, or the answer once it is shown. No replay |
| Shared by all | The weights: each step adds up the lessons of all nodes and parallel runs. The learning rate and growth look at the average error. No error passes between nodes, rounds or steps |
| Trained weights | Four maps: features, decisions (moves, own answer, doubt), and two for the match |

## One step [#step]

1. **Read.** A node takes in its neighborhood through fixed summaries, and its own memory.
2. **Decide**, in rounds. Each round it hears what its neighbors decided in the last one, and settles four things:
   - **Move:** where does my value go, and what does it turn into?
   - **Make:** or do I give an answer of my own?
   - **Match:** which linked node holds what I am looking for? It reads that node, and may take over its answer.
   - **Doubt:** how likely is my answer wrong? It always tells its neighbors its shares and
     its doubt, but its leading answer only once the doubt is below 3 %. That is also where it stops.
3. **Forecast.** What arrives, or, as far as it makes something, its own answer.
4. **Learn.** The truth teaches every round by itself.

## Learning [#learning]

| Question | Answer |
|---|---|
| What is the error? | truth × log(forecast) − forecast, for each node and round |
| Where does it travel? | Through the node's own two layers in that round. Never to another node, an earlier round or an earlier step |
| How large is a step? | Divided by the size of the input, and by the root of how much each input is used |
| Which inputs move? | Those that were taught least; what was taught much [holds back](/archive/growth-plan#keep), so a new task rarely overwrites an old one |
| How does it settle? | The rate halves when errors stall, and starts over when they jump |

## Settings and scores [#settings]

One setting for scenes and puzzles. Puzzles only have other lessons: some nodes are shown nothing in 1 of 4
([why](/archive/growth-plan#doubt)), and they stop once solved.

Full check of 2026-12-27, `python scripts/baseline.py`, 13 minutes on a laptop (`results/unit/fast.json`):

| Test | Score | Models |
|---|---|---|
| 12 of 14 puzzles | 1.00 (`last` 0.99) | 4 |
| Majority | 0.99 | 4 |
| Mazes | 0.96, worst 0.91 | 12 |
| Answers to questions without one (`far`) | 0 | 4 |
| Hold, delay 5, recall | 0.99, 1.00, 1.00 | 12 |
| First of two tasks kept | 1.00 on all 12; in separate tests 2 of 192 lost it (`results/keep/again-128.json`) | 12, 192 |
| Shapes, overlap after 1 / 8 steps | 0.731 / 0.245 | 4 |
| Graphs, overlap after 1 / 8 steps | 0.388 / 0.087 | 4 |
| Video, overlap after 1 / 10 steps | 0.579 / 0.117 | 4 |
| Video, error after 1 / 10 steps | 53 / 178 | 4 |

The settings were chosen on some of these seeds.

## Growth [#growth]

A unit starts with one level, no copies, no tally, and nodes that can only pass values on. A part is added once it has lowered the error
twice in a row. All 8 rounds are there from the start: grown one by one, they sometimes [stop too early](/archive/growth-plan#mazes).

| Part | Added in | Not added in |
|---|---|---|
| Making values | Every puzzle that needs an answer; graphs, but [too late](#late) | Shapes, video: values are conserved there |
| Tally | Majority | Shapes, graphs, video |
| Levels | Graphs, video | Shapes |
| Copies of the past | Recall, vote | Shapes, graphs, video |

### Growth can be late [#late]

On graphs, making values from the start nearly doubles the overlap 8 steps ahead (0.074 → 0.137, 4 seeds). Growth usually misses it in 900
steps: it only starts to pay after a few hundred, and each failed trial makes the next one twice as long.

- Each run is now compared with its own usual error, as runs differ in difficulty more than a part changes them. On graphs this raised one
  verdict from 0.7 to 2.5 standard errors.
- Turning it on everywhere is no way out: on video it raised the error 10 steps ahead from 183 to 1,090, and since [inputs hold back](/archive/growth-plan#keep) from 192 to 241 (one seed each; an earlier run without a raw record gave 192 and 1,252).
- With a single run it fails: recall and delay 5 were never solved. There, [comparing on the same step](/archive/growth-plan#first) (`--same 1`) solved both on 4 of 4 seeds.

## What breaks without each part [#off]

Measured on 2026-12-24, before the current settings, so full scores differ a little. The switches for match, telling and the round
before last are gone from the code since: these parts are always on. One part off at a time. Puzzles: broken cells 3 seeds, the others mostly one. Scenes: 900 steps (video 300), one seed;
graphs without match, telling or levels: the mean of 4 seeds, next to 0.410 / 0.103 with everything on, the
[scene setting](/archive/unit-plan#step); differences below 0.02 are noise. "Same" means no loss.

| Part | What it does | Puzzles and memory | Shapes, 1 / 8 steps | Graphs, 1 / 8 steps | Video, overlap 1 / 10 |
|---|---|---|---|---|---|
| **Everything on** | | 1.00; mazes 0.98, majority 0.92 | 0.758 / 0.279 | 0.395 / 0.086 | 0.543 / 0.097 |
| Making | Answers instead of passing on | Puzzle answers drop to guessing; memory same | Not used | **0.399 / 0.074 against 0.449 / 0.137** with it from the start (4 seeds) | Not used |
| Match | Finds a linked node by content | Look-ups 0.51, rule 0.83, two-step questions 0.46, chains 0.58, longer chains 0.56, mazes 0.66, motion 0.00 | Same | 0.392 / 0.076, too noisy to tell | Same |
| Telling and doubt | Neighbors hear shares and doubt, and the leading answer once it is sure | Two-step questions 0.57, chains 0.70, longer chains 0.70, mazes 0.62, majority 0.71 | Same | **0.411 / 0.081** | Same |
| The round before last | Tells news from echo | Majority 0.81 | Not run alone | Not run alone | Not run alone |
| Rounds beyond the second | Answers travel further | Mazes 0.72, majority 0.76, chains 0.85, longer chains 0.74 | 0.736 / 0.264 | Same | Same |
| Falling rate | Averages out noise | Majority 0.60, mazes 0.66, against a constant rate of 1; a lower one may lose less | **Better without** | Same | Same |
| Copies | Remember further back | Recall 0.50, vote 0.75 | Not used | Not used | Not used |
| Recent changes | Show what moves, and where to act | Same | **0.701 / 0.258** | **0.356 / 0.073** | 0.518 / 0.104 |
| Seeing the frame | The value and what is shown can differ | Not run | Same | Same | Same |
| Levels | Clusters decide together | Not used | Same | **0.392 / 0.083** | Same |

**What this says.** Moving scenes live on recent changes and moves; puzzles on matching, telling and making. Little is needed by both, and
only making, rounds, levels and copies are switched on by growth. Telling and levels help graphs
see further ahead; matching brings shapes and video nothing (one seed).

## Against the originals [#scores]

Results in one table, and the search for one learning rule: [plan](/archive/unit-plan#merge).

## Limits [#limits]

| Limit | Detail |
|---|---|
| No learning rule fits both halves | Scenes want full steps and a constant rate, puzzles gentle steps and a falling one ([tests](/archive/unit-plan#step)) |
| Speed | A full check takes 13 minutes; scenes are [the slowest](/plan#speed) |
| Growth is late | Making values on graphs is [usually missed](#late) in 900 steps |
| Forgetting | [Rare](/archive/growth-plan#keep), about 1 model in 100, for one pair of tasks where an input tells which is asked. Longer rows of tasks are not run |
| Lessons differ | Puzzles hide inputs in 1 of 4 lessons and stop once solved ([why](#settings)); the unit is the same |
| Each domain learns its own weights | One recipe, not one trained model |
| Small puzzles | At most 25 nodes |
| Not run in it yet | Digits, spoken digits, citations; acting |

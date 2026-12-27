---
title: Building the unit
description: "The finished plan of 2026-12-23 and 24 that led to the unit: keep samples and copies, learn features and how to combine them, grow only what pays. What is known, what gets removed, the steps and how each is judged."
---

# Building the unit

> Finished 2026-12-24 and kept as written. "Medium" is the earlier model for moving scenes. What comes next: [plan](/plan).

One small set of local rules that grows a solution for each problem, with fewer parts than today's
[flow medium](/models/flow). All six steps are done (2026-12-23); [the proposal](#next) for what follows is open.

## The form [#form]

| Part | What a node does | Learned? |
|---|---|---|
| **Keep** | Stores random samples of its input (what to recognize) and copies of random signals, one step late or held (what to remember) | No |
| **Learn** | Computes features and combines everything it reads, taught by its own one-step question | Yes: the delta rule, one layer or one hop back |
| **Grow** | Adds a part when its error stops falling; drops it if it didn't pay | By trial |

Two ways to combine: **learned weights** when the useful source is always the same, **matching by content** when it
changes from case to case.

## What stands behind it [#evidence]

| Claim | Evidence | Strength |
|---|---|---|
| Prototypes can be stored samples | Sound, digits and moving shapes score the same without prototype learning ([study](/studies/cell/frozen#still)) | 2 to 4 seeds; shapes one run |
| One reader over the codes beats coloring | Sound 0.98 against 0.29, digits 0.91 against 0.71 ([study](/studies/cell/frozen#reader)) | 4 seeds, two domains |
| Features must learn, at least on shapes | Fixed features: 0.74 → 0.51. On eight small puzzles random features suffice, but not random signals between nodes: mazes 0.92 → 0.74, majority 0.88 → 0.82 ([survey](/studies/cell/survey)) | One run; 4 seeds. Which of the two shapes need is open |
| Levels and copies can be grown | At least as good as the full model on shapes, video and holding, with fewer parts ([step 3](#step3)) | 8 seeds on shapes; code layers are not grown |
| Copies replace fading traces | A chain of 6 solves delay 5 and recall in the medium and costs other domains little ([step 2](#step2)). On small puzzles, copies added on trial solve 36 of 36 runs, also with 20% wrong answers ([study](/studies/cell/composition#memory)) | 3 to 4 seeds; growth saves size there, not accuracy |
| Combining several steps needs a one-step question per node | Two-step lookup 0.99 with them, 0.57 without (chance 0.25; [survey](/studies/cell/survey)). Nodes that forecast all their own inputs and share one rule need no questions chosen for them: 16 of 16 ([study](/studies/cell/composition#questions)). One shared match, reused every round, answers chains up to 20 deep after seeing depths 1 and 2 | Small puzzles, 10 nodes, so deep chains loop. If the halfway fact never shows: 0 of 16. Non-linear relations need learned features |

## Removed and added [#balance]

| Goes | Comes |
|---|---|
| Prototype learning; codes in the forecasting decision | A reader for questions about the whole scene |
| Coloring as the way to name things | Copies |
| Fading traces | Matching by content |
| Levels and copies set per domain | Growth: one setting, the length of the first trial |

## Steps [#steps]

Each step is judged on the whole [suite](/models/flow#scores), against today's model at the same budget, at a short and a
longer run. A step that fails is recorded and dropped.

| # | Step | Passes if |
|---|---|---|
| 1 | **Strip and read.** Stored samples, no codes in the forecast, readers for classes. Done, [below](#step1) | No domain loses more than 0.02, or 3% on video's error at 10 steps; digits and sound keep the reader's gain; Cora at least 0.75 |
| 2 | **Remember.** A chain of copies instead of traces. Done, [below](#step2) | Recall and delay 5 at 0.95; hold above 0.71; shapes and graphs within 0.02 of no memory |
| 3 | **Grow.** One rule for levels and copies: a part on trial must pay. Done, [below](#step3) | Within 0.02 of the full model at both speeds; one level at 1 px a step; memory puzzles still solved; few copies where no memory is needed |
| 4 | **Compose.** Nodes match by content, with the same weights every round, and read each other's last answers. Done, [below](#step4) | 8 seeds, the number reaching 0.95 reported; one control where the halfway fact never shows and one without reading answers; a second puzzle not used for tuning |
| 5 | **Freeze again.** One configuration for all domains. Done, [below](#step5) | Classes within 0.05 of a small backprop network at one pass; elsewhere no worse than settings chosen per domain |
| 6 | **Scale.** Larger images and graphs. Done, [below](#step6) | Cost per node stays flat, and accuracy holds |

All steps use the delta rule on a stream. The composition puzzles joined the suite in step 4.

## Step 1: strip and read [#step1]

Passed on all ten domains by the criteria above, with one configuration and one small cost: video one step ahead is about 5%
worse, in each of 3 seeds. The readers' settings (how to pick between the two, how neighbors vote, Cora's batches and passes)
were chosen on the same test sets, so their scores are tuned.

| Changed | Before | After |
|---|---|---|
| Prototypes | Running means | Stored samples |
| Forecast | Reads codes | Doesn't: within 0.02 on shapes, graphs and memory; video 187 against 185 at 10 steps, 73 against 69 at 1 (3 seeds) |
| Classes | Coloring: digits 0.71, sound 0.29, Cora 0.75 | [Readers](/models/flow#readers): 0.91, 0.99, 0.78 (Cora: 3 splits) |
| Time | About 14 minutes for nine domains | Under 4 minutes for ten |

Reading codes and plain sight together did worse than letting the better reader answer: sound fell to 0.92, Cora to 0.74.

## Step 2: remember [#step2]

Passed, except that hold is slow: its criterion is met on longer runs only.

| Same seeds, 4 each unless noted | No memory | 4 traces | **6 copies** |
|---|---|---|---|
| Shapes, 1 / 4 / 8 steps | 0.68 / 0.39 / 0.20 | 0.65 / 0.35 / 0.15 | 0.68 / 0.40 / 0.20 |
| Graphs, 1 / 4 / 8 steps | 0.37 / 0.20 / 0.07 | 0.36 / 0.17 / 0.06 | 0.36 / 0.19 / 0.07 |
| Recall / delay 5 | At chance | 0.99 / 0.56 | 1.00 / 1.00 |
| Hold after 300 / 1,200 steps (3 seeds) | At chance | 0.69 / 0.77 | 0.69 / 0.99 |

Digits, sound and Cora stay within 0.01 of step 1.

## Step 3: grow [#step3]

Passed, with one reservation: at 1 px a step, one of two seed sets kept two extra levels.

**The rule:** a part on trial works in a random half of the runs each step. It learns for half a window and is judged on the
other half: it stays if the runs with it erred less by two standard errors, **twice in a row**. If not, the next draw is
twice as wide; when all parts have been tried, the trials start over and last twice as long.

| Overlap at 1 / 4 / 8 steps, 1,000 steps, 8 seeds | Smallest | **Grown** | Everything on |
|---|---|---|---|
| Shapes, 1 px a step | 0.75 / 0.49 / 0.28 | 0.75 / 0.48 / 0.28 | 0.74 / 0.47 / 0.26 |
| Shapes, 2 px a step | 0.42 / 0.09 / 0.06 | **0.61 / 0.24 / 0.10** | 0.59 / 0.22 / 0.10 |
| Parts kept | None | 0 to 2 extra levels, no copies | 3 extra levels, 6 copies |

| Accuracy after 300 / 600 steps | **Grown** (16 seeds) | Everything on (12 seeds) |
|---|---|---|
| Hold | **0.89 / 0.94** | 0.70 / 0.83 |
| Delay 5 | 0.85 / 0.89; 1.00 after 1,000 | **1.00 / 1.00** |
| Recall | 1.00 / 1.00 | 1.00 / 1.00 |

- **Video** (3 seeds): squared error 60 / 180 grown with one extra level and no copies, 62 / 183 with everything on.
- **Growth can be late.** On delay 5 only the fifth copy helps, so narrow draws all fail first.
- **What failed:** one trial at 2 standard errors kept useless levels by luck; at 3 it missed delay 5. Lengthening and
  widening at once came too late.
- **What it doesn't do yet:** a grown model takes as long to run as the full one, since parts that are off are still computed.
  Readers don't forecast, so nothing is grown there.

## Step 4: compose [#step4]

Passed. `scripts/match.py` holds the rule: a node compares what it holds with what each neighbor holds, and reads what the
best matches hold and **last said**. The same weights serve every round, and no error passes from one round to another.

| Puzzle, at its worst depth of 1 to 8 | Score |
|---|---|
| **Chains of lookups**, learned at depths 1 and 2 | 1.00, 8 of 8 seeds |
| Without reading answers / without matching / shown depth 1 only | 0.33 / 0.40 / 0.32 |
| **Noisy keys**, not used for tuning | 0.98, 8 seeds |

| Cora, 3 splits | Accuracy |
|---|---|
| Match, two rounds | 0.77 |
| Without reading answers | 0.75 |
| Step 1's reader | 0.78 |
| All neighbors alike, two rounds | 0.76 to 0.78 |
| *Graph network, backprop* | *0.80* |

- Cora moved from the reader to the match. It loses about 0.01 and drops codes, made-up positions and the choice between two
  readers.
- Cora gains from reading answers, not from matching. That changes when links mislead: with two random links per true one,
  even weights fall to 0.54, and a match taught by the labels to 0.56. Taught by **forecasting the node's own words**, it
  keeps 0.72 (`scripts/links.py`, 4 splits). Not adopted yet.

## Step 5: one configuration [#step5]

`python scripts/suite.py` runs all twelve domains without options; the scores are on the [model page](/models/flow#scores).

| Criterion | Result |
|---|---|
| Classes within 0.05 of a small backprop network at one pass | Digits 0.91 against 0.87, sound 0.98 against 0.89. Cora 0.77 against 0.80, with 12 passes over its 140 labels |
| Elsewhere no worse than settings chosen per domain | Shapes, graphs, video, recall: yes. Hold is better, **delay 5 worse on short runs** (0.85 against 1.00) |

The settings were chosen on these domains, so this shows that one configuration fits them all, not that it fits a new one.

## Step 6: scale [#step6]

Passed. Every node now reads its neighbors from a fixed table, which replaced two slower ways.

| Nodes, 25,600 or more at once | Time per node and step | Overlap at 1 / 4 / 8 steps, grid | Graph |
|---|---|---|---|
| 400 | 1.15 µs | 0.56 / 0.24 / 0.10 | 0.38 / 0.20 / 0.07 |
| 1,600 | 1.66 µs | 0.72 / 0.49 / 0.31 | 0.39 / 0.23 / 0.09 |
| 6,400 | 1.97 µs; **1.18 µs** with 4 times the runs (3.36 before) | 0.73 / 0.50 / 0.32 | 0.38 / 0.21 / 0.08 |
| 25,600 | 2.40 µs | 0.78 / 0.58 / 0.39 | 0.37 / 0.19 / 0.07 |

- Per node, larger grids cost the same once the GPU is full. Times are for grids; one run of 300 steps each.
- Grids get easier with size, because objects have more room, so their gain is not a gain of the model.
- Weights grow only with the number of levels: 53,000 at 400 nodes, 111,000 at 25,600.
- A node with very many links would make the table wide. None of the domains has one.

## Tried and dropped: learning from own forecasts [#blind]

In a third of the runs, the medium read its own last forecast instead of the frame, never twice in a row, so it learned one
and two steps ahead with the same weights.

| | Real frames only | A third blind | Needed |
|---|---|---|---|
| Video, squared error at 10 steps (4 seeds) | 183 | 180 | Below 169, an empty frame |
| Shapes, overlap at 8 steps (4 seeds) | 0.22 | 0.21 | 0.24 |

Half the runs blind, also twice in a row: shapes 0.17. For chains of lookups short cases are enough; for forecasts they aren't.

## Tested after the plan: a lookup taught by forecasts [#own]

A node hides half of what it holds and learns which neighbors help it forecast that half; the answers teach only what to say.
This runs alongside the answers, with no separate phase.

| Cora, 4 new splits | True links only | Two random links per true one |
|---|---|---|
| Even weights | **0.79** | 0.61 |
| Match taught by answers | **0.79** | 0.65 |
| Match taught by both | **0.79** | 0.66 |
| The forecast lesson has its own weights, used only while it forecasts better than even weights | 0.78 | **0.70** |

- **It works where neighbors resemble each other,** as papers and their citations do. In the lookup puzzles they don't: there
  the lesson is noise, and at full step size it broke them (1.00 → 0.30).
- With the gate, or a step of 0.3 without one, chains keep 1.00; noisy keys fall from 0.97 to 0.93 and 0.92 (3 seeds).
- **Not adopted:** a second set of weights, a gate and a blur constant buy 0.05 on an artificial case.

## Why long forecasts fail [#drift]

One object per scene, no bounces, one trained model each; the shares are of the truth's.

| | Shapes, 1 / 10 steps | Video, 1 / 10 steps |
|---|---|---|
| Brightness kept | 1.00 / 0.98 | 0.99 / 0.99 |
| Sharpness kept | 0.79 / 0.28 | 0.77 / 0.27 |
| Way covered along the true path | 0.72 / 0.35 | 0.32 / 0.19 |
| Error (an empty frame: 1) | 0.15 / 1.04 | 0.42 / 1.15 |
| Error left after the best shift | 0.13 / 0.75 | 0.18 / 0.87 |

**Values are kept, but they move too little and spread.** Reading its own spread forecast, a node sees weaker change and moves
even less.

| Suspected cause or cure | Result |
|---|---|
| Digits move 2 px a step, a value 1 | No: at 1 px a step they lag as much, and with all levels too |
| **Motion by fractions of a pixel** (one object, clean scene) | **Yes: 0.91 of the way at the first step with whole steps, 0.38 to 0.48 with fractions.** A slow value jumps only now and then, and the node has to time it |
| Clutter: background, obstacles, a second object | Yes, later on: 0.72 → 0.40 to 0.44 of the way after 10 steps |
| A node on a large plain object sees only part of the motion | No: 0.85 of the way, 0.87 if patterned |
| Too few rounds of listening | Hardly: with 6 rounds and all levels, 0.43 of the way at the first step instead of 0.36 |
| Too little training | No: four times as long, 0.39 of the way at the first step and 0.17 at the tenth |
| Firmer moves while running blind (shares squared) | **Shapes at 8 steps 0.26 → 0.30**, 3 seeds, no new training. Video: no gain in overlap, more squared error |

**Moving is solved; timing isn't.** Fractional speeds, one object, first step ahead, 2 seeds:

| Every node is told | Way covered | Error |
|---|---|---|
| Nothing | 0.46 | 0.48 |
| Nothing, but remembers more (8 changes, 6 copies) | 0.45 to 0.51 | 0.47 |
| Its object's speed | 0.76 | 0.32 |
| **Its next jump** | **0.99** | **0.00** |

A node's memory stays behind when its value moves on, so more of it doesn't help.

**Squared error misleads here.** The ConvLSTM leads on it at 10 steps (156 against 183 to 198), but keeps only 0.12 of the
sharpness: it paints a wide smear. In overlap the medium is ahead (0.11 against 0.08).

## Memory that travels [#next]

**Built (`--trail 6`), off by default until decided.** A value takes the record of its own last moves along, by the same shares that
move the value. Before the record moves, the shares are corrected by what really came (shares times truth / forecast, 4 times).

| Way covered, mean of 3 seeds | Fractional motion, step 1 | Video, step 1 / 10 |
|---|---|---|
| No record | 0.45 | 0.40 / 0.18 |
| Record stays at the node (control) | 0.57 | 0.56 / 0.34 |
| Record travels, read through all six neighborhood summaries | 0.64 | 0.58 / 0.38 |
| **Record travels, cheap reading: a node's own and its neighbors' sum** | **0.62** | **0.58 / 0.41** |
| Record travels, but keeps what was forecast, not what came | 0.56 | |
| Told its true last six jumps | 0.70 | |
| The most six jumps allow, taken per axis | 0.71 | |

| Question | Answer |
|---|---|
| Bars | Video passed (0.50). **Fractional motion missed 0.70**, but the bar was at the limit of what six jumps can tell |
| Other domains, 3 seeds, 8 steps | Scenes 0.205 → 0.229, graphs 0.071 → 0.076 |
| Memory streams, 16 seeds, growth off | Hold 0.69 → 0.79, delay 5 level at 0.99 |
| Video, two digits | Overlap at 1 / 10 steps 0.57 / 0.12 → 0.63 / 0.14; squared error at 10 steps unchanged (182, 183) |
| What does the work | Mostly recording **what came**; on video, traveling adds only 0.02 to 0.04 |
| New numbers (full reading) | Not sensitive: 3 / 6 / 9 moves 0.61 / 0.64 / 0.63; 2 / 4 / 8 corrections 0.60 / 0.64 / 0.66 |
| Does it replace the carry? (full reading) | No: without the carry, delay 5 falls to 0.78 and scenes at 8 steps to 0.16 |
| Cost | 24% more time (full reading: 42 to 46%). Most of it is the wider input of every node, not the moving or correcting |
| Digits, sound, Cora, lookups | Not affected: they don't use the medium's moves |

**Two findings about growth** (before parts that are off were [skipped](#skip)):

| | |
|---|---|
| Parts that are off cost most of the time | Milliseconds a step on shapes: 46 with all parts computed, 16 with one level and no copies, 20 with the (scratch) trail added. Video: 154, 59, 69 |
| Growth sometimes misses the copies a delay needs | Delay 5, 24 seeds: 2 fail without the trail, 5 with it (too few to tell apart), none with growth off |

Judge long forecasts by overlap and way covered, no longer by squared error alone.

### Parts that are off are skipped [#skip]

| | |
|---|---|
| Copies | Exactly the same results, up to rounding |
| Levels | No longer learn while off. They still pay when tried: fast shapes, 600 steps, 3 seeds, 0.572 → 0.572 |
| Time | Shapes 25 → 15 to 20 s, video 60 → 51 s, graphs about 25 → 20 s |
| Limit | One part is always on trial. Letting trials rest would save more, but adds a rule |

## Merging the medium and the unit [#merge]

Order (2026-12-23): **merge → overview of the model → docs → acting (RL)**. The [unit](/studies/cell/composition#whole) solves the puzzles, the
medium the moving scenes; the merged one has to do both with one setting, within 0.02 of each.

| Step | State |
|---|---|
| A. How the medium reads | **Done.** Its six summaries can stay: any six independent looks do as well, and teaching them where to look adds little |
| B. One learning step for both | **Done**: each input's step is divided by the [root of its use](#step) |
| C. One unit in one file, `scripts/unit.py` | **Done.** One local error for everything: **truth × log(forecast) − forecast**. The puzzles run with `scripts/riddles.py` |
| D. One setting for everything | **Done, at a price**: shapes lose [0.03 to 0.05](#step). Growth settles the rest |
| E. Speed | Open: about three times the medium's time. In shapes and video, [matching brings nothing](/models/unit#off) |
| F. Growth finds every part that pays | Mostly: [late on graphs](/models/unit#late) |

**The merged unit against the originals**, one setting, new seeds, 2026-12-24

| | Originals | Merged unit |
|---|---|---|
| 12 of the 14 puzzles (3 seeds) | 1.00 | 1.00; motion needs 1,500 steps |
| Mazes, majority (3 seeds) | 0.97, 0.96 | 0.98, 0.92 |
| Hold, delay 5, recall (12 seeds) | 0.98, 1.00, 1.00 | 1.00, 1.00, 1.00 |
| First of two tasks kept (12 seeds) | 0.99 | 0.89 |
| Shapes, 1 / 8 steps (2 seeds) | 0.754 / 0.290 | 0.725 / 0.244; **0.748 / 0.278** with the scene setting |
| Graphs, 1 / 8 steps (2 seeds) | 0.387 / 0.077 | 0.387 / 0.079 |

**What growth decides now.** A part is added once it has lowered the error twice in a row, by the error the unit learns from.

| Part | Puzzles | Scenes |
|---|---|---|
| Making values | Added in every run | Not on shapes and video: values are conserved. On graphs it pays, but is [added late](/models/unit#late). Made freely, they blow up long video forecasts (error after 10 steps 2,478 against 165) |
| Rounds | 5 to 7 where answers travel far | 3 to 7 |

- Trials used to judge by the absolute difference. There "no answer" and "50/50" count the same, so a first step towards an answer never paid.
- Rounds that may also be taken away are fragile: one majority seed fell back to 0.72.
- The unit learns with the rounds that pay, but answers with all of them. Otherwise it runs out on chains longer than those it has seen (0.86 instead of 1.00).

### How large a step is [#step]

Scenes want **full steps** (divided by each input's use) and a constant rate. Puzzles want **gentle** ones (divided by the root) and a rate
that falls when errors stall. No rule tried does both, so the gentle one is the default, and `--even 1 --pace 0` is the scene setting.

| Rule | Shapes, 1 / 8 steps | Majority, mazes | First task kept |
|---|---|---|---|
| Full, constant rate, 3,000 steps | **0.779 / 0.317** (medium 0.782 / 0.324) | Not run together | |
| Full, falling rate | 0.757 / 0.282 | 0.89, 0.74 | |
| **Gentle, falling rate (default)** | 0.73 / 0.25; 0.736 / 0.263 after 3,000 | **0.92, 0.95** | **0.92** |
| Gentle, constant rate | 0.745 / 0.273 after 3,000 | 0.77, 0.72 | |
| Full after 3 examples | 0.750 / 0.273 | 0.94, 0.95 | 0.64 |
| Full, but less for inputs used less than average | 0.746 / 0.265 | 0.84, 0.80 | 0.92 |
| Divided by its use plus the average use | 0.714 / 0.212 | 0.90, 0.93 | 0.90 |
| Full for moves, gentle for the rest | 0.741 / 0.267; 0.734 / 0.262 after 3,000 | 0.92, 0.95 | 0.92 |

| How a node reads its neighbors, overlap after 8 steps, 2 seeds | Shapes | Graphs |
|---|---|---|
| Six summaries (today) | 0.214 | 0.065 |
| Six random looks | 0.159 | 0.055 |
| Six random looks, taught | 0.173 | 0.058 |
| **Six random looks, made independent** | **0.217** | **0.064** |

## Risks [#risks]

| Risk | Detail |
|---|---|
| The reader is tied to its nodes | It doesn't move to a graph of another size. A reader shared by all nodes loses the places |
| Growth decides for a whole group | All models trained side by side share one decision. Few runs make it noisy |
| Matching lives beside the forecasts | It answers questions. The medium still can't look things up while forecasting |
| Long forecasts | Values [move too little and spread](#drift); learning from own forecasts didn't help |

## Decided [#decided]

| Question | Decision, 2026-12-23 |
|---|---|
| May the reader's nodes share one error? This is a global signal, so the model is semi-local, not strictly local | Yes: sound 0.98, digits 0.91. Without it, each node learning from its own error: 0.96 and 0.87 |
| Drop coloring, or keep it beside the reader? | Dropped: Cora passed step 1 |
| A new unseen domain? | No: the ones we have are enough |

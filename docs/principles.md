---
title: Principles
description: "The findings so far, distilled: the unit and the models it came from (current direction), then one pattern repeated at the cell, circuit, population, and agent level, eight principles that hold across them, what failed, and what is still set by hand."
---

# Principles

What they serve: [the vision](/vision) of a cellular automaton that learns.

Distilled from the [studies](/studies). The first section is from 2026-12-20 to 24, the levels below from 2026-12-14.

## The unit [#unit]

First learned on a grid of cells that pass activity on ([model](/models/medium),
[study](/studies/cell/grid)).

| # | Principle | Evidence | What failed instead |
|---|---|---|---|
| 1 | **Information travels; it is not read from a patch** | Near h8 0.79, lean +0.68 | Local fields stop at the backprop ceiling (0.71, +0.08) |
| 2 | **Learn routing from the next frame, forecast by running forward** | Delta rule on links; one rollout gives every horizon | Sign targets per horizon; rollouts of rules trained on real frames only |
| 3 | **State and knowledge apart: tags record, links remember** | Blended tags (9 channels) beat 81 two-step channels | Wakes and fading memories in the input: read as a fainter ball |
| 4 | **A resource limit keeps state readable** | Each lit cell holding activity 1 made the links learn | Unbounded injection swamped the tags |
| 5 | **Control enters as link offsets** | Joystick h4 0.90 → 0.96, next step exact | — |
| 6 | **Acting needs interaction** | Plans catch 95 % only when own vs world is given | Every outside split, readout and value: streams that only add can't meet |

Open: speed, memory without input, interaction, reward as a learned signal.

From the same idea on [any graph](/models/flow) and the [survey](/studies/cell/survey), 2026-12-23:

| # | Principle | Evidence | What failed instead |
|---|---|---|---|
| 7 | **Keep without learning, learn the combination** | Stored samples match learned prototypes; plain copies solve delays and recall | Fixed features: moving shapes 0.74 → 0.51 |
| 8 | **Let a reader answer for the whole** | Sound 0.29 → 0.98, digits 0.71 → 0.91 ([study](/studies/cell/frozen#reader)) | Each node naming its own part |
| 9 | **A part must pay twice** | Grown models match full ones with fewer parts; the second trial tells use from luck ([plan](/archive/unit-plan#step3)) | One trial, strict or generous |
| 10 | **One rule for every round; short cases replace deep credit** | Shown one and two steps, a shared match answers eight ([study](/studies/cell/composition#depth)) | A rule per round; showing only one step |

From merging scenes and puzzles into [one unit](/models/unit), 2026-12-24:

| # | Principle | Evidence | What failed instead |
|---|---|---|---|
| 11 | **Conserve first; create only where it pays** | Making values: puzzles need it, video blows up with it (error after 10 steps 183 → 1,090) | Free making for everyone |
| 12 | **Judge a part by the error it learns from** | By the absolute difference, "no answer" and "50/50" count the same: puzzles never started | A separate score for growth |
| 13 | **Compare like with like** | Each run against its own usual error: a verdict rose from 0.7 to 2.5 standard errors | Runs with a part against other runs without it |
| 14 | **Learn with the rounds that pay, answer with as many as needed** | Chains longer than any seen: 0.86 → 1.00 | Stopping where training stopped |
| 15 | **Say "don't know" rather than guess** | Nothing made up in any variant tested | — |

From a small check with one run, 2026-12-25:

| # | Principle | Evidence | What failed instead |
|---|---|---|---|
| 16 | **Judge a part on the same step, with and without it** | One run: 40 of 40 grew the copies they needed, in 250 steps ([plan](/archive/growth-plan#growth)). In the unit, one run then solved recall and delay 5 on 4 of 4 seeds | Not a failure, but slower: comparing steps with the part to steps without it, as today, takes 600 steps |

Open: scenes learn best with full steps and a constant rate, puzzles with gentle steps and a falling one ([tests](/archive/unit-plan#step)).

## One pattern, four levels [#pattern]

From the circuit direction, 2026-12-14. Each level is a whole made of parts like itself one level down. The same
few rules keep coming back, and the ones that don't are listed as open.

| Level | Parts | Combined by | Learns from | Holds over time | Changes a part when |
|---|---|---|---|---|---|
| Cell | Inputs | A weighted sum, bounded | The truth: its error, normalized | Its weights | — |
| Circuit | 12 random cells | The answer cell's weights | One broadcast error, with the sign of use | Its own last outputs, delays up to 6 | The answer is wrong and stuck, or copies exist: the least used cell starts anew |
| Population | 8 random circuits per question | The **council**: one cell reading all circuits | Each circuit its own error | Frozen copies of what was solved, read by half of the circuits | A circuit is wrong and stuck, or copies exist: the worst starts anew |
| Agent | Questions: reward, surprise | A sum of their answers | Reward, and its own forecasts (the leader's) | Values: everything that follows, discounted | — |

A circuit is a cell spread over time; a population is a cell whose inputs are circuits; an agent sums the answers of
its populations. What differs is how parts are **taught**, not how they are **combined**.

## Eight principles [#eight]

| # | Principle | At work in | Evidence | What failed instead |
|---|---|---|---|---|
| 1 | **Combine parts by learned weights** | Cell, circuit, council, agent | Council: lives 0.73 → 0.79 ([council](/studies/population/council)) | Votes, taking turns, the single best part |
| 2 | **Draw at random, then select by error** | Wiring, traits, circuits | One circuit 89% of starts; a population 98% ([rules](/studies/circuit/rules)) | Designed layouts; evolving whole agents |
| 3 | **Differ a little; don't pass opinions sideways** | Circuits in a population | Identical circuits −0.17; different learning rates alone suffice ([diversity](/studies/population/diversity)) | Followers of the leader or the council grow alike and add nothing |
| 4 | **A part that can answer alone learns from its own error**; one that can't hears the whole's | Circuits; cells in a circuit | Circuits taught by the council's error: hidden states 0.34 against 0.63 ([council](/studies/population/council#principles)) | One error for every level |
| 5 | **Change only what has stopped improving** | Cells in circuits, circuits in populations | `xgoal` 0.44 → 0.75, catch's ball 0.81 → 0.89 ([growth](/studies/population/diversity#rule)) | Replacing whatever is wrong; replacing at surprises |
| 6 | **Keep what is finished and read it as input** | Kept copies; answers to other questions | Six levels of skills 93% against 26% ([skills](/studies/population/skills)); hidden states 0.93 against 0.01 ([questions](/studies/population/questions)) | Copying winners into recruits; sharing work in progress |
| 7 | **Measure against the truth, not yourself** | Signal scales; tolerance | Rewards × 0.01 change nothing ([act](/studies/agent/act)); one tolerance for on/off and graded answers ([tolerance](/studies/circuit/tolerance)) | Scales fixed by hand; learning gated by one's own surprise |
| 8 | **Surprise says where to look, not whether to learn** | Agent | `recall` 0 → 0.70, and luck gets boring ([curiosity](/studies/agent/curiosity)) | Rewarding surprise forever; rewarding progress |

Two rules of method sit under all of them: **ties go to the simpler option**, and, until
2026-12-28, **learn from the present only**. The second was dropped: [practice from memory](/models/mind#difference) made acting many times quicker to learn.

## Signals that decide [#signals]

Three comparisons do all the deciding. Each one is measured where the evidence is.

| Signal | Compares | Decides | Used by |
|---|---|---|---|
| Error | Answer against the truth, beyond an eighth of its typical jump | Whether to learn | Every cell, the council |
| Stuck | Recent error against the longer one (above 0.8) | Whether to change a part | Circuits, populations |
| Surprise | Error against what is usual at this place | Where to go | Agents |

Being wrong is not a reason to change, and being surprised is not a reason to learn.

## Where the pattern breaks [#open]

| Gap | Why it matters |
|---|---|
| The agent's questions are summed with equal weights | A council would learn them, and curiosity could fade once reward is sure |
| Nothing renews or keeps at the agent level | Growth when stuck and kept copies exist below, not here |
| Two cells: the pools' cell has surprise, the circuits' cell has not | The planning agent fails without its surprise-weighted updates; circuits never tried them |
| A cell holds an amount only through loops | Stored bits are exact; stored amounts drift (0.18 at once, 0.46 after 1,000 steps) |
| Planning | The circuits that act have no model of what follows |

## Set by hand [#constants]

Each is a candidate to become a drawn trait or a measured signal.

| Constant | Value | Level |
|---|---|---|
| Cells per circuit, delays, settling passes | 12, up to 6, 4 | Circuit |
| Learning rates (drawn), council's rate | 0.35–1.0, 0.1 | Cell, population |
| Tolerance, as a share of the truth's jump (drawn ×0.8–1.6) | 1/8 | Cell |
| "Solved", "stuck" | 0.0625, 0.8 | Circuit, population |
| Renewal and replacement intervals, grace | 250, 300, 1,500 steps | Circuit, population |
| Circuits per question, room for copies | 8, by caller | Population |
| Discount, random moves, how long they last | 0.9, 10%, ~3 steps | Agent |
| How fast an error becomes usual | 0.001 | Agent |

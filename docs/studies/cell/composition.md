---
title: Memory and composition
description: "How a locally taught unit finds the memory it needs and combines several steps: copies on trial, nodes that forecast their own inputs, and one content match reused every round, also on noisy features."
date: 2026-12-23
level: [Cell, Circuit]
tags: [memory, composition, growth, matching, local, cora]
---

# Memory and composition

The [survey](/studies/cell/survey) left four questions open: how a unit finds the memory it needs, where a node's own
questions come from, whether steps can be chained, and whether matching survives noise. Small puzzles, one mechanism
at a time.

## Summary [#summary]

| Question | Answer |
|---|---|
| How does a unit find the memory it needs? | Copies on trial: one per signal, kept only if they help more than luck would |
| Who asks a node's questions? | Nobody has to: nodes forecast all their own inputs, which works if the halfway fact sometimes shows |
| Can steps be chained? | Yes, to every depth tested, if all rounds share one rule and one- **and** two-step cases are seen |
| Does a unit know when to stop? | Yes, once it can say "don't know", and passes on only its leading answer |
| Does matching pay on real data? | On Cora, once some links mislead, and only if taught by forecasts, not by labels |
| Does matching survive noise? | Yes, close to a rule that is told how features relate. If they relate non-linearly, the match needs **learned** features |

The unit that remains: **keep** the last answer and a chain of copies, **match** by content with the same weights every
round, **forecast** the own inputs and learn from nothing else, and **say "don't know"** until an answer is there.

## Results [#results]

Runs count as solved at 0.95 or more, on fresh examples and on seeds not used for choosing.

### Memory: copies on trial [#memory]

A copy shows what its signal showed a step ago, and keeps its value while that signal is blank; it learns nothing. One
reader is taught by the delta rule, on one stream. 12 seeds each at 0, 10 and 20% wrong answers while learning; room for 64.

| Puzzle | Solved | Copies kept |
|---|---|---|
| No memory needed | 36 of 36 | 0 to 3 |
| Input 6 steps ago | 36 of 36 | 6 |
| Last cue shown | 36 of 36 | 1 to 3 |
| Majority of three delays | 36 of 36 | 6 to 8 |

| Rule | Why |
|---|---|
| One copy per signal | Two copies of a signal are identical and split the credit, so both look useless and go together |
| A new copy must gain √(2 ln n) standard errors, n copies tried so far | A fixed bar lets some through by luck once hundreds are tried |
| Draw twice as many after a failure, then rest ever longer | Copies halfway along a chain earn nothing, so a draw must be able to hold the whole chain |

**Growth saves size, not accuracy:** 64 copies fixed from the start, one per signal, solve everything too.

### Questions: forecasting the own inputs [#questions]

Two-step lookup, two puzzles, 8 seeds each. A guess is checked only when the world shows the answer.

| Where the halfway fact shows | Solved |
|---|---|
| Among a node's 9 inputs, the others irrelevant or noise | 16 of 16 |
| Only to the last node, as answers to one-step questions; all nodes share its rule | 16 of 16 |
| Never (control) | 0 of 16 |

- The first two hold with 20% wrong answers, and with answers shown 3% of the time (32 of 32 each).
- Before this, answers were given, and random questions were drawn from a pool of 27 and redrawn if unread: 11 of 12
  seeds on each puzzle. It took a reader that starts over at each draw, or its habits hid the useful question.

### Depth: one rule for all rounds [#depth]

Follow k − 1 links, then read the value there. Each round, every node matches by content and reads what the found node
holds and last said.

| Rule | Depths seen | Solved at every depth tested |
|---|---|---|
| **Shared by all rounds, local** | 1 and 2 | **12 of 12**, to depth 20 |
| The same, one example a step | 1 and 2 | 6 of 6, to depth 20 |
| The same, 20% wrong answers | 1 and 2 | 6 of 8 (mean 0.98) |
| Shared, local | 1 | 0 of 12 |
| One rule per round, local | 1 and 2 | 0 of 6: chance from depth 3 on |
| Shared, local | 3 | 0 of 6 |
| Shared, backprop | 3 | 6 of 6, to depth 8 |

**Short cases replace deep credit.** Backprop can learn from three-step questions alone; the local rule needs to see one and
two steps. With a_j the share node j gets and h_j the share of the credit it deserves, the match learns by
Δlook = x_i (h_j − a_j) x_j, summed over j: a delta rule.

### Stopping: saying "don't know" [#stop]

Follow links until a node that holds a value; nobody says how far. Learned on short chains, scored on long ones (up to 8
rounds), where every node has the shared match and up to 10 rounds.

| A node stops when | Right on long chains | Answers a question that has none | Seeds |
|---|---|---|---|
| Its answer stops changing | 0.89 | Always | 6 |
| One answer has a share of 0.8 | 0.73 | 0.99 | 6 |
| **"Don't know" no longer leads** | **1.00**, in exactly the rounds needed | **Never** | 12 |
| The same, 20% wrong answers / one example a step | 1.00 / 1.00 | Never | 8 / 6 |
| The same, but passing on shares | 0.63 | Always | 6 |
| *Told the length* | *1.00* | | *6* |

| Rule | Why |
|---|---|
| "Don't know" is an answer like the others, and every node starts with it | Otherwise slight guesses, passed around, grow into false certainty |
| When the answer shows, the last round is taught it; an earlier round too if its guess was right, else "don't know" | If the last round is spared, saying "don't know" always wins |
| Nodes pass on only their **leading** answer | Shares of doubt fade from round to round |

### Noisy features [#noise]

Keys become directions in 16 dimensions, new ones in every example, with noise on every copy and links written in another
basis. Two-step questions; the reference is told how features relate and takes the nearest key.

| Case | Match | Reference | Seeds |
|---|---|---|---|
| Noise half the signal | 1.00 | 1.00 | 6 |
| Noise 0.75 of the signal | 0.89 | 0.90 | 6 |
| Noise as large as the signal | 0.65 | 0.68 | 6 |
| 64 meaningless features added | 0.99 | 1.00 | 4 |
| **Non-linear relation**, plain match | 0.41 | 1.00 | 3 |
| Non-linear, 256 random features | 0.38 | 1.00 | 2 |
| Non-linear, 64 or 128 learned features | **0.99 to 1.00** | 1.00 | 4 each |
| Non-linear and noise half the signal, 64 learned | 0.39; 0.65 with 4 times the steps | 0.75 | 4; 2 |

### Real data: links that mislead [#links]

Cora with random links added; the match rule in 2 rounds, 20 labeled papers per topic, 4 splits not used for choosing.
Test accuracy:

| Random links per true one | 0 | 2 | 4 |
|---|---|---|---|
| **Match taught by forecasting its own words** | 0.78 | **0.72** | **0.69** |
| Match taught by the labeled papers | 0.79 | 0.56 | Not run |
| All neighbors weigh the same | 0.79 | 0.54 | 0.37 |
| Fixed rule: weight by shared words | 0.69 | 0.69 | 0.67 |
| GCN, backprop | 0.81 | 0.55 | 0.41 |
| No neighbors | 0.59 | 0.59 | 0.59 |

A paper hides half of its words and learns which neighbors' words forecast them, without labels. 140 labels are too few to
teach a match. Matching pays only where neighbors differ in worth: on clean Cora it gains nothing.

## Limits [#limits]

| Limit | Detail |
|---|---|
| Mostly puzzles | At most 11 nodes; what carries over to the medium is in the [plan](/plan) |
| Links | The random links are artificial, on one dataset; no attention network trained by backprop was compared |
| The halfway fact is there by design | How often real domains show it is unknown |
| Chains loop | With 10 nodes, depths beyond 10 add little evidence |
| Stopping | Tested with clean keys and chains that end; counting a given number of steps is another matter |
| Reach of copies | Room divided by the number of inputs: a delay of 20 with 5 inputs fails with room for 64 and works with 128 |
| Growth is slow | Delay 6 is solved on 6 of 8 seeds after 5,000 steps, on all after 20,000 |
| Errors add up | At noise 0.75: 0.94 at depth 1, 0.82 at depth 6; the reference falls as much |
| One stuck run | 27 inputs, one example a step: 1 of 8 seeds never learned; cause unknown |

## Next [#next]

| Gap | Test | Passes if |
|---|---|---|
| Noisy and non-linear is slow | Compare with stored samples, or average several looks | Reaches the reference in 6,000 steps |

Tried in the medium and dropped: reading its own last forecast in a third of the runs, as the depth result suggests. Video at
10 steps 180 against 183 with real frames only (an empty frame: 169; 4 seeds), shapes at 8 steps 0.21 against 0.22
([plan](/plan)). Whether its forecasts blur is unchecked.

## Reproduce [#reproduce]

Scores and options are in `results/spares/`, `ask/`, `foresee/`, `depth/`, `noisy/`, `links/` and `stop/`.

| Part | Command |
|---|---|
| Memory | `python scripts/spares.py --problems now delay last vote --rules start trial --seeds 12 --flip 0.1` |
| Random questions | `python scripts/ask.py --rules turn --fresh 1 --seeds 12` (also: `none`, `keep`, `hand`) |
| Own forecasts | `python scripts/foresee.py --runs 16 --lr 1 --steps 2500 --seeds 8` |
| Depth | `python scripts/depth.py --seen 1 12 --deep 20 --seeds 12` (also: `--rules apart`, `--learn bp`) |
| Noise | `python scripts/noisy.py --noise 0 0.5 0.75 1 --seeds 6` |
| Non-linear relation | `python scripts/noisy.py --fold 1 --lift 64 --teach 1 --ids fresh --noise 0 --seeds 4` |
| Stopping | `python scripts/stop.py --rules knows --crisp 1 --seeds 12` (also: `told`, `most`, `settled`, `sure`) |
| Links | `python scripts/links.py --wrong 0 2 4 --first 10 --splits 4 --sharp 3` (slow: about 80 s a run for `words`) |

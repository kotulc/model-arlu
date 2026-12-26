---
title: Memory and composition
description: "How a locally taught unit finds the memory it needs and combines several steps: copies on trial, nodes that forecast their own inputs, one content match reused every round, and all parts in one unit."
date: 2026-12-23
level: [Cell, Circuit]
tags: [memory, composition, growth, matching, local, cora]
---

# Memory and composition

The [survey](/studies/cell/survey) left four questions open: how a unit finds the memory it needs, where a node's own
questions come from, whether steps can be chained, and whether matching survives noise. Small puzzles, first one mechanism
at a time, then [all in one unit](#whole).

## Summary [#summary]

| Question | Answer |
|---|---|
| How does a unit find the memory it needs? | Copies on trial: one per signal, kept only if they help more than luck would |
| Who asks a node's questions? | Nobody has to: nodes forecast all their own inputs, which works if the halfway fact sometimes shows |
| Can steps be chained? | Yes, to every depth tested, if all rounds share one rule and one- **and** two-step cases are seen |
| Does a unit know when to stop? | Yes, once it can say "don't know", and passes on only its leading answer |
| Does matching pay on real data? | On Cora, once some links mislead, and only if taught by forecasts, not by labels |
| Do the parts work together? | Yes: one unit with one setting reaches 0.95 or more on all 14 puzzles |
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

### All parts in one unit [#whole]

One unit with the same settings on 14 puzzles, 4 seeds each. Growth is left out: the unit has six copies from the start.
The last two columns share their seeds; the first has others.

| Puzzle | Neighbors added up | One match per kind of link | **As adopted, with all changes below** |
|---|---|---|---|
| Chain of unknown length | 0.84 | 1.00, in 2.1 rounds | **1.00**, in 3.1 |
| Chain longer than learned | 0.74 | 1.00, in 3.8 rounds | **1.00**, in 4.6 |
| The same without an answer: how often it gives one | Nearly always | 1% | 1% |
| Mazes | 0.77 | 0.93 (0.98 on other seeds) | **0.97** |
| Majority on a ring of 15 | 0.76 | 0.72 | **0.96** |
| Logic, rule, lookup, two-step lookup | 1.00 | 1.00 (other seeds) | **1.00** |
| Motion, counting, holding, delay, last cue, majority of delays | Not run | 1.00 (other seeds) | **1.00** |

| What joining them changed | Why |
|---|---|
| **The match replaces the sum of the neighbors** | A sum grows with their number and drowns the match. An untrained match is already an average. It must run within each kind of link: with none kept apart, counting falls to 0.58 |
| Doubt is a forecast of its own, "is my answer wrong?" | As one of the answers it took weight from the others, and mazes suffered |
| A node remembers what it said the round before the last | It is what both neighbors have counted, so it can be [subtracted](#ceiling). Without it majority stays at 0.86 |
| The learning rate [adjusts itself](#rate), and answers come from a running average of the weights | At a constant rate the rule jitters: majority 0.91; with the average alone 0.89 |
| Shares are passed on as log odds | Same score, in 3,000 steps instead of 9,000 |
| A node stops below 3% doubt, not 10% | Majority 0.94 → 0.96, for one more round on chains |
| Nodes always pass on shares and doubt, the leading answer only once out of doubt | Mazes need the shares, chains the leading answer |

The effects of single changes on majority come from the 2 seeds used for choosing, at 9,000 steps; the running average from 4 new ones.

### A learning rate without an end [#rate]

The table above was made with a rate that falls to 0 by a schedule. After that, nothing new can be learned. Now a slower rate is on
trial, like a new copy: if the errors of 100 steps are not clearly lower than before, the unit tries half the rate, and keeps it only
if they then are. If they are clearly higher, the rate starts over. The second task turns every answer into the next one.

| 4 new seeds | Schedule | **On trial** | On trial, second task |
|---|---|---|---|
| Majority | 0.95 | **0.97** | 0.96 (schedule: 0.04, 2 seeds) |
| Mazes | 0.95 | 0.95 | 0.91 |
| Chains, both | 1.00 | 1.00 | 1.00 |
| Logic, rule, lookup, two-step lookup | Not rerun | 1.00 | 1.00 |
| The six over time | Not rerun | 1.00 | Not run |

Halving without checking that it paid can shrink the rate for good: majority 0.82 with the same look-back of 100 steps (2 seeds).

### Majority: what is missing [#ceiling]

In 8 rounds every node can hear from the whole ring, so 1.00 is possible. Large networks, 3 seeds, a node says one number a
round:

| Taught | Remembers its report of the round before the last | One rule per round | One rule for all rounds |
|---|---|---|---|
| Round by round, no error in between | No | 0.89 | 0.84 |
| **Round by round, no error in between** | **Yes** | **1.00** | **0.96** |
| Backprop through the rounds | No | 1.00 | 0.89 |
| Backprop through the rounds | Yes | 1.00 | 0.99 |

- Averaging with the neighbors reaches 0.84 at best.
- **Local teaching isn't the limit, memory is.** What both neighbors report overlaps, and the overlap is what the node itself
  knew a round earlier. Remembering that, it can subtract it and count everyone once.
- The unit now has this memory and reaches 0.96, as much as the large network with one rule for all rounds.

## Limits [#limits]

| Limit | Detail |
|---|---|
| Mostly puzzles | At most 25 nodes; what carries over to the medium is in the [plan](/archive/unit-plan) |
| Links | The random links are artificial, on one dataset; no attention network trained by backprop was compared |
| The halfway fact is there by design | How often real domains show it is unknown |
| Relearning is harder | Mazes with turned answers reach 0.91, against 0.95 the first time |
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
([plan](/archive/unit-plan)). Whether its forecasts blur is unchecked.

## Reproduce [#reproduce]

Scores and options are in `results/spares/`, `ask/`, `foresee/`, `depth/`, `noisy/`, `links/`, `stop/`, `whole/` and `ceiling/`.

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
| All parts in one unit | `python scripts/whole.py --first 400 --seeds 4 --rate cool --slow 0` (`--puzzles` for some; the ones over time take minutes) |
| Majority ceiling | `python scripts/ceiling.py` |
| The unit without a part | `python scripts/whole.py --puzzles majority --without older` (also: `odds`) |
| Learning rate | `python scripts/whole.py --first 500 --seeds 4 --then 1` (also: `--rate cool --slow 0`, `fixed`) |

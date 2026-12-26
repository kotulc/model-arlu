---
title: One configuration
description: "The flow medium with one configuration on nine known domains, then once on spoken digits it had never seen: 0.29 where a small network gets 0.89. Its codes were fine, its way of answering was not: one linear reader over them gets 0.98. Prototypes need no learning, and levels can be grown."
date: 2026-12-23
level: [Cell]
tags: [flow, generality, sound, classification, growth]
---

# One configuration

**Principle:** a general model needs no settings per domain. If one configuration holds on a domain it was never tuned
for, the claim is real; if not, the failure shows which part is domain knowledge.

## Summary [#summary]

| Question | Answer |
|---|---|
| Does one configuration run everywhere? | Yes, on ten domains; it costs Cora 0.05 |
| Does it do well on an unseen domain? | **No:** spoken digits 0.29, small network 0.89 (chance 0.10) |
| Why not? | The answer, not the features: letting each node pick a color fails where one [reader](#reader) over the same codes gets 0.98 |
| Do prototypes have to learn? | No: [stored samples](#still) do as well |
| Can the number of levels be found instead of set? | [Mostly](#growth): growth matches the full model where levels matter, and keeps some that don't. One setting so far |

## Choosing the configuration [#choice]

Fixed beforehand: as many levels as the graph allows, three code layers, 128 prototypes. Open: whether nodes see the
frame itself (sight), and whether they keep four fading traces of their value. The rule, also fixed beforehand: each score as a
share of the best candidate's, averaged over the nine domains; under 0.02 apart is a tie and the simpler one wins.

| | Sight 0, traces 0 | **Sight 0, traces 4** | Sight 1, traces 0 | Sight 1, traces 4 |
|---|---|---|---|---|
| Shapes, overlap at 4 steps | **0.41** | 0.36 | 0.41 | 0.40 |
| Random graph, overlap at 4 steps | **0.21** | 0.17 | 0.21 | 0.18 |
| Video, error at 10 steps (lower is better) | 196 | 185 | 190 | **172** |
| Digits | 0.69 | **0.71** | 0.58 | 0.57 |
| Cora (0.75 with one level) | **0.70** | 0.70 | 0.69 | 0.65 |
| Hold / delay 5 / recall (chance 0.50) | 0.56 / 0.51 / 0.48 | **0.71 / 0.62 / 0.99** | 0.48 / 0.51 / 0.48 | 0.68 / 0.58 / 0.98 |
| Two tasks in turn, both at the end | 0.96 | 0.97 | 0.98 | **1.00** |
| **Average share of the best** | 0.88 | **0.95** | 0.85 | 0.94 |

Traces buy memory and cost shapes and graphs. The loss on graphs repeats over seeds, at 300 and 1,000 steps. Scaling the traces
down removes it, and the memory with it.

## Spoken digits [#sound]

2,700 clips of ten spoken digits, 32 frequency bands over 48 steps, one pass; 300 test clips by the same speakers.

| Model | One pass | Ten passes |
|---|---|---|
| **Flow medium, frozen configuration, run once** | **0.29 ± 0.06** | — |
| Logistic regression, backprop | 0.84 | 0.95 |
| Small network, backprop | 0.89 | 0.97 |
| GRU, backprop | 0.65 | 0.97 |

## One reader instead of coloring [#reader]

Found after the frozen run, so sound no longer counts as unseen for it. One linear cell per class reads the codes of
all nodes, taught by the medium's own delta rule in the same single pass. The medium's decisions aren't trained. Four fresh seeds per cell.

| The reader's input | Sound | Digits (6,400 images) |
|---|---|---|
| Codes, prototypes learn | 0.98 ± 0.01 | 0.91 ± 0.00 |
| **Codes, prototypes are stored samples** | **0.98 ± 0.01** | **0.91 ± 0.00** |
| As many random features of the raw input | 0.93 ± 0.01 | 0.89 ± 0.01 |
| The raw input | 0.77 ± 0.06 | 0.85 ± 0.02 |
| *The medium's own answer* | 0.29 | 0.71 |
| *Small network, backprop* | 0.89 | 0.87 |

- **It can be fully local.** The reader adds up a vote from every node; what the nodes share is one error, ten numbers sent
  to all. When each node learns from its own error instead, sound gets 0.96 (0.98 shared) and digits 0.87 (0.91), on the
  same 4 seeds.
- **Places matter.** With codes averaged over the nodes of a level, the reader gets 0.39 to 0.61 on sound (2 seeds).
- **Most of it is in the finest level:** 0.98 on sound and 0.90 on digits, read alone (2 seeds).

## Parts that never learn [#still]

Moving shapes, 1,000 steps, one run each.

| Kept as drawn | Overlap at 1 / 4 / 8 steps |
|---|---|
| Nothing | 0.74 / 0.50 / 0.29 |
| **Prototypes** (stored samples) | **0.75 / 0.52 / 0.31** |
| Features | 0.51 / 0.25 / 0.09 |

## Growing levels and code layers [#growth]

Start with one level and no codes. When the mean error of 50 steps is no longer 3% below the 50 before, add a level or a
code layer. When the error stalls again, keep the part if it lowered the error by 3%; otherwise remove it and stop adding
its kind.

| Moving shapes, 1,000 steps, 3 seeds | 1 px a step | 2 px a step | Ends with |
|---|---|---|---|
| Smallest | 0.74 / 0.47 / 0.26 | 0.40 / 0.09 / 0.06 | 1 level, no codes |
| **Grown** | 0.74 / 0.47 / 0.27 | **0.60 / 0.22 / 0.10** | 2–4 levels, 0–1 code layers |
| Everything on | 0.74 / 0.49 / 0.28 | 0.60 / 0.23 / 0.10 | 4 levels, 3 code layers |

- Grown media take about half the time of the full one.
- At 1 px a step the added levels gain nothing: the test for keeping a part is too generous.
- Codes don't help forecasts here. They earn their place in the reader.
- On Cora the error never stalled in 60 steps, so growth stayed at one level without choosing to (0.74, against 0.70 with
  everything on).

## Limits [#limits]

| Limit | Detail |
|---|---|
| Few runs | Two to four seeds; one for the parts that never learn |
| Easy test clips | The same speakers as in training |
| The reader is tied to its nodes | It can't move to a graph of another size |
| Random features come close on digits | Much of the gain there is the number of inputs |
| No unseen domain left | The reader needs a new one, chosen before tuning |

## Reproduce [#reproduce]

```bash
python -I scripts/fsdd.py                                      # sound: downloads/fsdd/bands.npz
python scripts/suite.py                                        # the ten domains with today's model
python scripts/reader.py sound --inputs codes seen random raw  # also: digits, cora
python scripts/sound.py mlp                                    # also: gru, logistic
```

The scores on this page come from the model as it was before [step 1 of the plan](/archive/unit-plan#step1), which removed coloring, moving
prototypes and codes in the forecast, and [step 2](/archive/unit-plan#step2), which replaced the traces. The growth trial, `results/growth/grow.patch`, is a change to that version.

Use the GPU environment's Python ([guide](/guide#gpu)). Results: `results/suite/frozen*.json`, `results/reader/`, `results/growth/`.

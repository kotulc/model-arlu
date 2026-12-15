---
title: Diversity, Followers, and Growth
description: "Circuits must differ, but a small difference is enough. Circuits that hear their leader or the council grow alike and add nothing. Starting circuits anew too early costs more than it brings: circuits now change only when stuck, or when there are copies to build on."
date: 2026-12-14
level: [Circuit, Population]
tags: [selection, self-organization, recruitment, circuits]
---

# Diversity, followers, and growth

The [council](/studies/population/council) combines many opinions. How different must they be, does it help to feed the
shared opinion back, and when should a circuit be replaced?

## Summary [#summary]

| Question | Answer |
|---|---|
| Does diversity matter? | Yes. Identical circuits pass 0.30 of the hidden-state exams, different ones 0.48 |
| How much is needed? | Little. The same wiring and first weights with different learning rates and tolerances is as good as full variety |
| Should circuits hear their leader or the council? | No. They make the same mistakes more often, and the council gains nothing |
| When should a circuit change? | When it is **stuck**, or when there are **copies to build on**. Otherwise it needs time |
| What does that bring? | `xgoal` 0.44 → **0.75**, catch's ball 0.81 → **0.89**, no clear loss elsewhere |

## The rule [#rule]

| A wrong circuit | Before | Now |
|---|---|---|
| Still improving: recent error below 0.8 of its longer one | Renewed and replaced | **Left to learn** |
| Stuck | Renewed and replaced | Renewed and replaced |
| Copies of solved problems exist | Renewed and replaced | Renewed and replaced, so new parts can read them |

Recent error covers about 100 steps, the longer one about 500. Renewing changes one cell, replacing the whole circuit.

## Principles tested [#principles]

Screens on other seeds than the results below. Gains are against the council version.

| Principle | If yes | If no | Result |
|---|---|---|---|
| **A council needs members that err differently** | Protect diversity | One good circuit, copied, would do | **Yes**: −0.17 ± 0.03 with identical circuits |
| **Diversity must be designed in**: wiring, weights, traits | Draw everything at random | It grows by itself | **No**: traits alone are enough (+0.02 ± 0.02), and errors end up as different (correlation 0.49 against 0.52) |
| **Followers build on their leader** | Feed its answer back | Independence matters more | **No**: hidden states −0.02 ± 0.03, `xgoal` −0.03 ± 0.03 |
| **Everyone should hear the council**, then answer again | Feedback between levels | Same | **No**: typical circuit right 0.78 → 0.94, but errors alike 0.52 → 0.76; council +0.01 ± 0.03 |
| **Fresh circuits are always worth a try** | Replace whatever is wrong | Learning needs time | **Only with copies to read**. Without any growth `xgoal` rises by 0.28 ± 0.02, but lives fall from 0.81 to 0.46 and parity 4 from 1.00 to 0.75 |
| **A new skill is the moment to recruit**: one new circuit per copy | Growth follows success | Error decides | **No**: lives −0.17 |
| **Grow on surprise**: only when the error rises | One signal for all levels | Being stuck is the signal | **No**: parity 4 0.93 → 0.72, lives −0.06 ± 0.02 |
| **Grow when stuck** | Patience while learning | Copies need more | Yes, but lives −0.03 to −0.04 unless copies count too |

## Results [#results]

Same seeds before and after; none were used for choosing the rule.

| Test | Before | Now | Gain |
|---|---|---|---|
| 14 tiny worlds, mean | 0.797 | **0.819** | All from `xgoal` |
| `xgoal` | 0.44 | **0.75** | Agents that fail: 8% |
| Worlds, half of the circuits blind to the action | 0.73 | **0.79** | |
| Catch, ball: 8, 16, 24 circuits | 0.73, 0.85, 0.86 | **0.85, 0.91, 0.91** | +0.12 ± 0.03, +0.05 ± 0.01, +0.05 ± 0.01 |
| Catch, paddle | 0.977 | 0.973 | −0.003 ± 0.001 |
| Twelve puzzles | 1.000 | 0.988 | −0.013 ± 0.007. On other seeds −0.004, +0.006 |
| Questions about hidden states | 0.800 | 0.796 | −0.004 ± 0.009. On other seeds +0.016, +0.006 |
| Long lives, problems passed | 0.801 | 0.806 | +0.005 ± 0.013. On other seeds +0.004, −0.006 |

How stuck is stuck? Parity 4 passed, 60 runs each:

| Threshold: recent over longer error | Any wrong circuit | 0.8 | 0.9 | 1 |
|---|---|---|---|---|
| Parity 4 | 0.98 | 0.98 | 0.92 | 0.82 |
| `xgoal` | 0.47 | 0.72 | 0.75 | 0.75 |

## Insights [#insights]

| Insight | Where it fits |
|---|---|
| **Opinions are worth hearing once, at the top.** Passed sideways they make members alike | Population: the council reads circuits, circuits don't read the council |
| **What to share is finished work**, not work in progress | Kept copies and answers to *other* questions help; the leader's present answer doesn't |
| **Being wrong is not a reason to change; no longer improving is** | Growth at every level. Cells are renewed by the same test |
| **New members pay when there is something new to read** | Copies turn replacement from a loss into a gain. This explains the gain found in the [module study](/studies/population/module#principles) |

## Limits [#limits]

- The rule has two reasons to change and one new setting (0.8). A single reason that covers both wasn't found.
- Diversity was only tested with 8 circuits per question and on small problems.
- Followers heard answers only. Reading a leader's inner cells wasn't tried.
- `recall` stays at 0.

## Which principle next [#next]

| # | Principle | Test | If yes | If no |
|---|---|---|---|---|
| 1 | **Surprise replaces tolerance** | A cell counts an error only if it is large for itself | One cell for pools and circuits, no setting per question | Tolerance belongs to the task |
| 2 | **A cell can hold its own value** | Stored amounts; `recall` | Fills the gap between one step and forever | Loops are enough |
| 3 | **Progress is the signal everywhere** | Agents explore where the error is falling, as circuits are left alone while theirs is | One signal for growth and curiosity; opens `recall` | Exploration needs its own drive |

## Reproduce [#reproduce]

`python scripts/recipe.py puzzles` (also `questions`, `joint`, `life`, `catch`) and `python scripts/act.py`. The screens ran in
temporary scripts. For catch use the GPU environment of the [guide](/guide#gpu).

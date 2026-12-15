---
title: Surprise and Tolerance
description: "Can surprise replace the tolerance that each question needed? Not as a learning gate: an error that stays the same size is never surprising, so it is never learned. What works is a tolerance relative to how far the truth jumps, one rule for on/off and graded answers."
date: 2026-12-14
level: [Cell, Circuit, Population]
tags: [surprise, learning, selection]
---

# Surprise and tolerance

Errors below a tolerance count as none, so stored values hold still ([memory](/studies/circuit/circuit-memory#alternatives)). But the
tolerance was set per question: 0.25 for on/off answers, 0 for values. Can each level set it itself, by surprise?

## Summary [#summary]

| Level | Tested | Result |
|---|---|---|
| Cell | Learn only from errors beyond the circuit's own recent error | **No**: questions −0.10, acting −0.07; worse the stricter |
| Cell | Tolerance as a share of how much the truth varies | Yes for clean truths, **no** for noisy frames: catch's ball 0.85 → 0.51 |
| Cell | **Tolerance as a share of the truth's typical jump** | **Adopted**: on/off answers exactly as before, acting level, catch mixed |
| Circuit | "Wrong" means worse than the council | **No**: hidden states −0.33, lives −0.16 |
| Circuit | "Solved" relative to the jump | No gain: identical on on/off answers, acting −0.02 |
| Population | Keep a copy when the council is surprised | No gain beside the current rule; alone −0.14 |

## The rule [#rule]

| | Before | Now |
|---|---|---|
| Tolerance | Set per question: 0.25 or 0 | An eighth of the truth's typical jump, drawn per circuit (×0.8 to ×1.6) |
| Typical jump | — | The truth's largest change in a step, where it changes, followed slowly (rate 0.001) |
| On/off answers | 0.25 | Jump 2, so 0.25: the same |
| Values | 0 | A small share of how far values move |

The council uses the same rule. "Solved" (squared error 0.0625) stays as it was.

## Principles tested [#principles]

| Principle | If yes | If no | Result |
|---|---|---|---|
| **Learn only when surprised**: error beyond k times the recent error | One rule, no setting | Surprise doesn't fit learning | **No**. k = 1: questions −0.10 ± 0.06, acting −0.07 ± 0.03. k = 4: almost nothing is learned (puzzles 0.10). An error that stays the same size never counts |
| **Every error counts** | No setting at all | Something must be ignored | **No**: parity 4 0.60, questions −0.07 to −0.10 |
| **Tolerance follows the truth's spread** (1/8 of its standard deviation) | One rule | Spread is the wrong measure | Fine on clean truths (lives +0.035 ± 0.02, acting level). **Fails on catch**: most pixels are off, so the spread is small and every speck of noise counts |
| **Tolerance follows the truth's jumps** | Size of changes, not their frequency | Jumps are the wrong measure | The mean jump fails on catch too: noise makes every pixel jump a little. **The largest jump works** |
| **A circuit is wrong if it is worse than its peers** | No constant for "solved" | Absolute errors matter | **No**: most circuits are always worse than the council, so they are replaced again and again |
| **Keep what worked when the world changes** | Copies taken at surprises | Copies taken when solved | No gain |

## Results [#results]

Same seeds as the [growth study](/studies/population/diversity#results); the earlier rule against the new one.

| Test | Before | Now |
|---|---|---|
| Twelve puzzles, lives, questions, joint | | **Identical**, run for run |
| 14 tiny worlds, mean | 0.815 | 0.818 (+0.003 ± 0.004 per world) |
| `recall` after 30,000 steps | 0.65 | 0.70 |
| Catch, ball: 8, 16, 24 circuits | 0.85, 0.91, 0.91 | 0.87, 0.92, 0.92 |
| Catch, paddle | 0.97, 0.98, 0.98 | 0.93, 0.94, 0.95 |

## Insights [#insights]

| Insight | Where it fits |
|---|---|
| **Surprise says where to look, not whether to learn** | It works for curiosity ([agent](/studies/agent/curiosity)) and fails as a gate in cells and circuits |
| **A steady error is the one to learn**; only noise should be ignored | Tolerance measures the noise floor, not progress |
| **Measure the truth, not yourself** | Scales taken from the truth (its range, its jumps) work; scales taken from one's own error drift with learning |
| **Size, not frequency** | Rare events, a ball in one pixel of 120, must not shrink what counts as an error |

## Limits [#limits]

- Noise in the truth still raises the tolerance a little: catch's paddle −0.03.
- "Solved" stays a fixed 0.0625. It suits signals scaled to −1..+1, which callers must provide.
- Screens used 4 to 40 runs per variant; only the results table is a full confirmation.

## Reproduce [#reproduce]

`python scripts/recipe.py puzzles` (also `questions`, `joint`, `life`, `catch`) and `python scripts/act.py`. The screens ran in
temporary scripts.

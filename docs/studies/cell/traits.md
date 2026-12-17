---
title: Traits per cell
description: "Should every cell draw its own learning rate and tolerance, instead of sharing its circuit's? It looked even or better in a screen, but on unused seeds it is slightly worse: lives −0.02, recall −0.13. Traits stay per circuit."
date: 2026-12-14
level: [Cell, Circuit]
tags: [traits, diversity, learning]
---

# Traits per cell

One template cell should carry diversity in its parameters. Today a cell draws its delay and its reads, and shares its
circuit's learning rate and tolerance. Should each cell draw those too?

## Summary [#summary]

| Tested | Result |
|---|---|
| Learning rate and tolerance drawn per cell (same ranges); each cell hears errors beyond its own tolerance | **No**: even in a screen, slightly worse on unused seeds |

Not adopted. Traits stay per circuit.

## Principles tested [#principles]

| Principle | If yes | If no |
|---|---|---|
| Diversity within a circuit helps: cells that learn fast and slow, strict and loose | All traits move into the cell | A circuit works best as one unit with one pace |

## Results [#results]

| Test | Per circuit | Per cell |
|---|---|---|
| **Screen** (other seeds): puzzles, questions | 0.98, 0.86 | 0.99, 0.92 (n.s. per case) |
| Screen: lives, acting (6 worlds) | 0.80, — | 0.79, within ±0.03 |
| Screen: stored bit, miss after 1,000 steps | 0.065 | 0.030 |
| **Confirmation** (unused seeds): puzzles, questions | 0.988, 0.796 | 0.988, 0.797 |
| Lives: passed; early | 0.806; 0.513 | 0.788 (−0.018 ± 0.017); 0.503 |
| Three machines, second visit: passed early | 0.456 | 0.437 (−0.019 ± 0.014) |
| 14 tiny worlds | 0.823 | 0.813; `recall` 0.31 → 0.18 |

## Insights [#insights]

| Insight | Fits the model as |
|---|---|
| A circuit wants one pace | Its cells learn from one shared error; mixed rates let some cells undo what others learned |
| The screen's gain didn't hold | Questions on four machines, ten seeds each, were too few to see a ±0.06 effect |

## Limits [#limits]

- One way of drawing: independent per cell, same ranges. Drawn per circuit, then varied slightly per cell, is untested.
- `recall` decides most of the acting difference, and it varies a lot between seeds.

## Reproduce [#reproduce]

Screened in temporary scripts; confirmed with `python scripts/recipe.py puzzles` (also `questions`, `life`, `joint`) and
`python scripts/act.py` on a copy of `arlu/circuit.py` with the change.

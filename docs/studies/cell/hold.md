---
title: Holding
description: "Can a cell that holds part of its last value give circuits memories between one step and forever? Not as tried: holding cells, drawn per cell, never helped and hurt recall. Circuits can't learn to average noisy evidence over time, with or without holding cells: the limit is how they learn, not what a cell can hold."
date: 2026-12-14
level: [Cell, Circuit]
tags: [memory, traits, learning]
---

# Holding

A cell keeps nothing but its weights; a circuit remembers through loops. Stored bits are exact, stored amounts drift
([council](/studies/population/council#memory)). The first parameter of one template cell: a **hold** `h`, drawn per
cell, so that some cells change slowly.

## Summary [#summary]

| Tested | Result |
|---|---|
| Half of the hidden cells hold, time scales 2 to 64 steps | **No**: no gain anywhere; `recall` 0.36 → 0.20, puzzles −0.03 |
| The same, learning from a trace of what each cell read | **No**: noisy signals unchanged, stored bits miss 0.32 more |
| Without "truth after a mistake", with and without holding | No better: the copy of the truth isn't what blocks averaging |

Not adopted. The cell stays as it is.

## Principles tested [#principles]

| Principle | If yes | If no |
|---|---|---|
| A cell's own drawn time scale gives circuits memory between one step and forever | Hold becomes the first parameter of the template cell | Loops are enough, or learning is the limit |
| A holding cell must learn from what it read over its time scale | Traces belong to holding | Credit over time is not the limit |

The rule tried: `z = h · last + (1 − h) · R tanh(v / R)`. Hidden cells hold with chance ½, at a time scale `1 / (1 − h)`
drawn log-uniformly from 2 to 64 steps. The answer cell never holds. Holding doesn't change where a loop settles, only how
fast, so it could slow drift but not store an amount forever.

## Results [#results]

Same seeds, difference ± standard error.

| Test | Before | Holding | Trace |
|---|---|---|---|
| Stored amount, miss after 1,000 steps | 0.37 | 0.45 (+0.08 ± 0.05) | 0.41 (+0.04 ± 0.06) |
| Stored bit, miss after 1,000 steps | 0.07 | 0.09 (+0.03 ± 0.04) | 0.39 (+0.32 ± 0.06) |
| Sign of a signal in noise 1 / 2 / 4 / 8, running freely | 0.87 / 0.59 / 0.51 / 0.49 | +0.01 / −0.05 / −0.01 / −0.01 | −0.06 / 0.00 / −0.02 / −0.02 |
| Twelve puzzles | 0.98 | 0.96 (−0.03 ± 0.02) | — |
| `recall` / `hidden` (acting, 10,000 steps) | 0.36 / 0.83 | 0.20 / 0.81 (−0.17 ± 0.09, −0.02 ± 0.01) | — |
| `cue`, `far`, `xgoal`, `casino` | 0.84, 0.89, 0.86, 0.70 | within ±0.05, none better | — |

The noisy signal flips once in 50 steps on average; an average over about 20 steps would say its sign right about 98%
of the time at noise 2. Circuits manage 59%, and 52% when the truth is not copied in after mistakes.

## Insights [#insights]

| Insight | Fits the model as |
|---|---|
| Circuits can't learn to average noisy evidence over time | A gap in learning, not in what cells can hold: the error reaches a cell only for what it does now or did `delay` steps ago |
| Online scores hid it | Corrected online, copying the last truth looks 98% right; only free running shows the gap |
| A trait that only costs is dropped by selection only slowly | Holding cells answer late; circuits that draw many of them lose time first |

## Limits [#limits]

- Screens only: 10 seeds (puzzles, signals), 4 (acting).
- One distribution of time scales, and the answer cell never held.
- Traces ignore `delay`, and their size isn't normalized like the plain update.

## Reproduce [#reproduce]

The screens ran in temporary scripts on copies of `arlu/circuit.py`; the rule above is all they changed.

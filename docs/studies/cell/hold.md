---
title: Holding
description: "Can a cell that holds part of its last value, credit that follows a cell's own loop, choosing circuits by their own error, or less truth while learning give circuits memories between one step and forever? No: none helped, and holding hurt recall. Circuits latch: their loops are flip-flops that noisy evidence can't flip, so on a noisy signal they do worse than reading the present input."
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
| Credit through a cell's own loop (traces, capped) | **No**: noisy signal −0.07, stored amounts and bits level |
| Slower learning rates (0.02 to 0.1) | No: noisy signal level, except +0.07 at noise 1 |
| Circuits and council chosen by their own error (a shadow that never gets the truth) | **No**: noisy signal −0.07 |
| Truth copied in after a mistake only with chance ½, or a chance drawn per circuit | **No**: ½ −0.06, drawn −0.02 (ties elsewhere) |

Not adopted. The cell stays as it is. Why circuits fail: [they latch](#latching).

## Principles tested [#principles]

| Principle | If yes | If no |
|---|---|---|
| A cell's own drawn time scale gives circuits memory between one step and forever | Hold becomes the first parameter of the template cell | Loops are enough, or learning is the limit |
| A holding cell must learn from what it read over its time scale | Traces belong to holding | Credit over time is not the limit |
| Credit follows a cell's own loop: its trace carries back through its weight on its own last output | The update becomes exact for loops; circuits learn to average | Credit over time is not the limit |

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

The noisy signal flips once in 50 steps on average. Its sign, scored running freely on fresh streams:

| Noise | Present input alone | Best moving average | Circuits |
|---|---|---|---|
| 1 | 0.84 | 0.96 (over 3 steps) | 0.87 |
| 2 | 0.69 | 0.88 (5–10 steps) | 0.59 |
| 4 | 0.60 | 0.77 (10–20 steps) | 0.51 |
| 8 | 0.55 | 0.66 (20 steps) | 0.49 |

Credit through a cell's own loop, `trace ← slope · read + back · trace`, with `back` the cell's weight on its own last
output times its slope: exact for a cell's own loop, and the current rule where that weight is 0. Uncapped it exploded
on stored bits (a flip-flop needs a weight above 1); capped at 0.9:

| Test | Before | Loop credit | Loop credit, no truth copied in |
|---|---|---|---|
| Noisy signal, noise 1 / 2 / 4 / 8 | 0.87 / 0.59 / 0.51 / 0.49 | −0.11 / −0.07 / +0.01 / −0.01 | −0.17 / −0.11 / 0.00 / −0.02 |
| Stored amount, miss after 1,000 steps | 0.37 | 0.34 (−0.04 ± 0.07) | 0.33 (−0.04 ± 0.05) |
| Stored bit, miss after 1,000 steps | 0.07 | 0.05 (−0.01 ± 0.01) | 0.05 (−0.02 ± 0.04) |

## Latching [#latching]

At noise 2, over 2,000 free-running steps in which the truth flips about 43 times, most circuits never flip: 0 to 3
times, at 50% right. A few flip hundreds of times (they follow the input). None averages. Their loops are flip-flops
that the weak, noisy input can't push over; in learning, the truth copied in after a mistake does the flipping, so
they never learn to flip on their own evidence. Without the copy, hidden loops latch the same way.

## Choosing and teaching [#choosing]

Two rules one level up, on the same tests (noise 2; difference ± standard error):

| Rule | Noisy signal | Stored bit, amount (miss after 1,000) | Puzzles |
|---|---|---|---|
| Before | 0.59 | 0.07, 0.37 | 0.98 |
| Leader, growth, keeping, and council by each circuit's own error: a shadow shares its weights and inputs but never gets the truth | 0.52 (−0.07 ± 0.02) | — | — |
| Truth copied in after a mistake with chance ½ | 0.53 (−0.06 ± 0.02) | 0.03, 0.40 | 0.97 (count 3: 0.9 → 0.7) |
| Same, the chance drawn per circuit (0 to 1) | 0.58 (−0.02 ± 0.02) | 0.05, 0.37 | 0.98 |

Selection can't find leaky circuits that learning never makes, and practising without the truth makes circuits worse, not
leakier.

## Insights [#insights]

| Insight | Fits the model as |
|---|---|
| Circuits learn latches, not averages | Right for bits, wrong for evidence: no rule yet chooses a leaky loop over a flip-flop |
| Online scores hid it | Corrected online, copying the last truth looks 98% right; only free running shows the gap. All studies are now scored this way ([guide](/guide#recording)) |
| Neither the cell's form nor credit over time is the limit | Holding, loop credit, and slower learning all fail the same way |
| Nor choosing or teaching | Own-error selection and less truth while learning fail too: the gap is in what learning makes |
| A trait that only costs is dropped by selection only slowly | Holding cells answer late; circuits that draw many of them lose time first |

## Limits [#limits]

- Screens only: 10 seeds (puzzles, signals), 4 (acting).
- One distribution of time scales, and the answer cell never held.
- Traces ignore `delay`, and their size isn't normalized like the plain update.

## Reproduce [#reproduce]

The screens ran in temporary scripts on copies of `arlu/circuit.py`; the rule above is all they changed.

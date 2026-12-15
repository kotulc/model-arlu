---
title: Keep and Reuse
description: "A library of circuits that worked does not help on new puzzles, except where the new one needs the same pattern. On a puzzle that returns it helps a lot: a population that keeps frozen copies of its best is 90% right in its first 1,000 steps back, against 75% for recruiting alone."
date: 2026-12-13
level: Population
tags: [selection, recruitment, memory, circuits, reuse]
---

# Keep and reuse what worked

Tests the direction [keep and reuse](/ideas#reuse): nature preserves useful patterns, so should new
populations start from circuits that worked instead of from chance? Code: `scripts/library.py`,
`scripts/returning.py`.

> Run before [sign of use and renewal](/studies/circuit/rules). What came of it: kept circuits are worth
> **reading**, not copying ([skills as building blocks](/studies/population/skills)).

## Summary [#summary]

| Question | Answer |
|---|---|
| Do past winners help on **other** puzzles? | On average no: −0.01 to +0.00. Their learned weights hurt (−0.09) |
| Is anything passed on? | Yes, one pattern: a long delay. Winners of "5 steps ago" lift "3 steps ago" from 66% to 100% of circuits |
| What is worth keeping? | Traits and delays for a related puzzle, learned weights for the same puzzle. First weights add nothing |
| Do kept circuits help when an **old** puzzle returns? | **Yes: 0.90 against 0.75** right in the first 1,000 steps, better in 20 of 20 runs |
| Do kinds have to be named? | No. Recent error finds the right copy: 93% of the answers given by copies come from one kept on the same puzzle |

## Library for new populations [#library]

The five puzzles that few random circuits solve; on the others nearly any circuit wins, so winning says
nothing. 184 winners of 200 populations. Then new populations of 24, drawn from the winners of the *other*
four puzzles or of the *same* puzzle. 10 unused seeds × 4 starts × 5 puzzles, 12,000 steps.

Share that passes, averaged over the run, as gain over chance (s.e.):

| Kept from each winner | Others: one circuit | Others: population | Same: one circuit | Same: population |
|---|---|---|---|---|
| Traits | +0.01 (0.01) | +0.00 (0.02) | +0.09 (0.01) | +0.07 (0.02) |
| + wiring, signs, delays | +0.01 (0.01) | −0.01 (0.02) | +0.25 (0.04) | +0.08 (0.02) |
| + first weights | +0.01 (0.01) | −0.01 (0.02) | +0.26 (0.04) | +0.07 (0.02) |
| + learned weights | −0.04 (0.01) | −0.09 (0.03) | +0.66 (0.04) | +0.31 (0.03) |

Chance: 0.32 for one circuit, 0.69 for a population. Half library, half random: the same picture (others +0.01,
same +0.06 without learned weights).

**Who helps whom.** Circuits passing at the end, over chance, when traits, wiring, signs, and delays are kept:

| Won on ↓, used on → | Flip | Count to 3 | 3 steps ago | 5 steps ago | Parity 4 |
|---|---|---|---|---|---|
| Flip | | +0.07 | +0.04 | −0.06 | −0.02 |
| Count to 3 | +0.01 | | −0.02 | −0.06 | −0.05 |
| 3 steps ago | +0.00 | +0.08 | | −0.00 | −0.01 |
| 5 steps ago | +0.00 | +0.07 | **+0.34** | | −0.07 |
| Parity 4 | +0.00 | −0.02 | −0.18 | −0.06 | |

| Finding | Evidence |
|---|---|
| The pattern is the delay | All 36 winners of "5 steps ago" have a cell with a delay of 4 or more. Given their wiring, 98% of circuits solve it, against 9% |
| It works one way | A long delay also serves a short one; not the reverse |
| Logic passes on little | Parity 4: 19% with its own winners' wiring, 9% by chance. The rest is learned each time |
| A blind draw wastes the library | The one pattern that helps is a small part of it, and the others take its place |

## Copies for puzzles that return [#returning]

Three of the twelve puzzles in turn without notice, 5,000 steps each, then the same three again. 16 circuits,
pruned to 8, then the worst restarts. 20 unused seeds.

| Rule added | |
|---|---|
| Keep | When the best circuit's error falls below what it ignores, and no kept copy is that good, a copy is kept. It never learns again, but it may answer |
| Quick judge | Who answers is decided by the last ~100 steps instead of ~500. Who is dropped or copied still depends on ~500 |

| Second visit | Right, first 1,000 steps | Right, whole visit | Passes at the end | Gain, first 1,000 (s.e.) |
|---|---|---|---|---|
| Recruit | 0.75 | 0.90 | 0.82 | — |
| Recruit, quick judge | 0.76 | 0.90 | 0.80 | +0.01 (0.00) |
| All 16 stay | 0.85 | 0.93 | 0.80 | +0.10 (0.03) |
| Keep | 0.81 | 0.94 | 0.85 | +0.06 (0.02) |
| **Keep, quick judge** | **0.90** | **0.96** | 0.83 | **+0.15 (0.03)** |

| Finding | Evidence |
|---|---|
| Both rules are needed | The quick judge alone does nothing. Without it a copy is noticed only after easy puzzles have been learned again |
| About one copy per puzzle | 3.3 copies for three puzzles; 5.8 with the slow judge, which can't tell in time that a copy already fits |
| Largest where learning is slow | "5 steps ago" 0.34 → 0.82, count to 3 0.57 → 0.84 |
| The first visit is unchanged | 0.76 against 0.75: copies cost nothing there |

## Limits [#limits]

- It doesn't raise the share that passes the test at the end (0.83 against 0.82): a copy is as good as the
  circuit was when kept. It saves time, not skill.
- Less clear against keeping all 16 circuits: better in 12 of 20 runs.
- Only three puzzles per run, so the number of copies never mattered. No rule drops a copy yet.
- Puzzles only; untested in catch or the agent.
- New numbers set by hand: 100 steps for the quick judge, 8 places for copies.
- The choice of rules was made on 8 other seeds.

## Reproduce [#reproduce]

| Results (`results/estimator/`) | From |
|---|---|
| `library-winners.pt`, `library-test.pt` | `python scripts/library.py build 40`, then `test` |
| `returning.json` | `python scripts/returning.py` |

A first screen on all twelve puzzles (2 seeds, 4,000 steps) found no gain either; it is not in the repository.

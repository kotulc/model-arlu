---
title: Skills
description: "When new circuits can read the answers of frozen ones that worked, a population builds on what it knows. Over a life of mixed problems it passes 80% instead of 58%, and stacks six levels of skills with little loss (96% to 93%). Learning alone stops at the second level."
date: 2026-12-13
level: [Circuit, Population]
tags: [reuse, recruitment, memory, depth, circuits]
---

# Skills

Follows [keep and reuse](/studies/population/library): copying old circuits didn't help with new problems.
Here they aren't copied but **read**: the answer of a kept circuit is one more input for the circuits that
are still learning. Code: `scripts/life.py`, `scripts/skills.py`, `scripts/fast.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Does reading kept circuits help with new problems? | **Yes, if they are built from known ones**: 71% passed against 36% |
| And with unrelated ones? | No, and at no cost: new problems pass early (after 1,000 steps) as often, 0.41 |
| How deep can skills be stacked? | At least six levels: 92–96% passed at each. Alone: 96%, then 48%, then about 25% |
| Should recruits be copies of the kept circuit that fits the present best? | No: slightly worse than random ones |
| Which kinds are worth having? | Delays and two-input logic. Kept states (flip, hold) help nothing here |

## Rules [#rules]

| Rule | |
|---|---|
| Keep | Every 300 steps: if the best circuit's error over ~500 steps is below what it ignores, and no copy is that good now, a frozen copy is kept. It may answer too |
| Read | Half of the learning circuits read the answers of all copies as further inputs. New and [renewed](/studies/circuit/rules) cells connect to them |
| Recruit | Every 300 steps the worst circuit that is still wrong, if older than 1,500 steps, starts anew at random |

Copies may read older copies. That is where depth comes from: nobody plans the layers.

## A life of mixed problems [#life]

Four inputs, 8 learning circuits, 20 problems of 6,000 steps each, without notice: new skills (30%),
random functions of two earlier problems (40%), and returns (30%). 60 unused lives. Scores are fresh tests,
running freely without the truth: "early" after 1,000 steps of a problem, "passed" at its end; both need all
1,760 test answers right.

| Population | New: early, passed | Combined: early, passed | Returning: early, passed | **All passed** | Copies |
|---|---|---|---|---|---|
| Earlier cell rules, recruits | 0.35, 0.79 | 0.10, 0.32 | 0.31, 0.71 | 0.58 | |
| [New cell rules](/studies/circuit/rules), recruits | 0.41, 0.89 | 0.15, 0.36 | 0.42, 0.78 | 0.64 | |
| + keep | 0.41, 0.89 | 0.17, 0.36 | 0.60, 0.77 | 0.64 | 13 |
| **+ keep and read** | 0.41, 0.86 | **0.37, 0.71** | **0.72, 0.86** | **0.80** | 18 |

| Finding | Evidence |
|---|---|
| Reading is what pays | Passed +0.16 over keeping alone (s.e. 0.02); passed early +0.12 (0.02) |
| Copies rarely answer themselves | They give 2–10% of the answers. Their use is as inputs |
| Recruits still matter | Without them 0.75 passed, −0.05 (0.02) |
| **Recruits that start from what fits now** | 0.76, −0.04 (0.02). This was the "next test" of the [library study](/studies/population/library): closed |

### What matters [#parts]

60 other lives; difference to all parts (0.79 passed).

| Change | Passed | Passed early |
|---|---|---|
| Random signs instead of the sign of use | −0.07 (0.02) | −0.06 (0.02) |
| No renewal | −0.06 (0.02) | −0.03 (0.02) |
| Neither | −0.12 (0.02) | −0.12 (0.02) |
| Every circuit reads the copies, none works from the inputs alone | −0.09 (0.02) | −0.01 (0.02) |
| A cell reads each copy with chance 0.5 | −0.01 (0.01) | +0.02 (0.02) |
| ... with chance 0.1 | −0.02 (0.02) | −0.03 (0.02) |
| Room for 12 copies | −0.01 (0.01) | +0.02 (0.02) |
| Room for 6 | −0.04 (0.02) | −0.03 (0.02) |
| 4 learning circuits; 16 | −0.02 (0.02); −0.01 (0.01) | −0.02 (0.02); +0.02 (0.02) |

### Longer lives [#long]

60 problems, 20 lives:

| Population | Passed | Passed early |
|---|---|---|
| New cell rules | 0.56 | 0.28 |
| + keep | 0.56 | 0.34 |
| + keep and read, room for 60 | **0.71** | **0.37** |
| ... room for 24 | 0.68 | 0.36 |
| ... room for 12 | 0.68 | 0.37 |

Copies pile up, about 50 in 60 problems, and more room keeps helping a little. A full library just stops
growing; no rule drops a copy yet.

## Towers [#tower]

Level 1: four random skills. Every further level: four random functions of two problems from the level
below. The best of 8 circuits after 12,000 steps; 40 seeds. Share passed:

| Level | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Inputs only | 0.96 | 0.48 | 0.27 | 0.21 | 0.23 | 0.26 |
| **Inputs and all kept circuits** | 0.96 | **0.95** | **0.93** | **0.92** | **0.94** | **0.93** |

At level 6, 99.9% of the answers are right, against 83%. Circuits get 4 to 20 kept answers to read and aren't
told which two matter.

## Which skills to have [#kits]

Hard problems on the same four inputs, learned with twelve kept circuits of one kind. Best of 8
circuits after only 6,000 steps, 40 seeds. Share passed:

| Kit | Parity 4 | Any logic of 4 | 5 steps ago | XOR of two delays | Count to 3 | Machines, 4 or 6 states |
|---|---|---|---|---|---|---|
| None | 0.82 | 0.97 | 0.88 | 0.00 | 0.03 | 0.08 |
| Delays (1–3 steps) | 0.53 | 1.00 | **1.00** | **0.62** | 0.03 | 0.04 |
| XOR of pairs | **1.00** | 1.00 | 0.80 | 0.00 | 0.03 | 0.05 |
| AND, OR of pairs | **1.00** | 1.00 | 0.85 | 0.00 | 0.03 | 0.05 |
| States (flip, hold) | 0.53 | 1.00 | 0.75 | 0.00 | 0.03 | 0.05 |
| Three of each | 0.97 | 1.00 | 0.85 | 0.35 | 0.03 | 0.03 |

| Finding | Evidence |
|---|---|
| A kit helps where the problem contains it | Pairs build parity; delays build longer delays and functions of them |
| Useless copies cost something | Parity 4: 0.82 → 0.53 with delays or states |
| **No kit helps with a hidden state** | Counting and machines. What does: [several questions](/studies/population/questions) |

After 24,000 steps most of these differences are gone. Only XOR of two delays still needs its kit (0.00
against 0.95).

## Limits [#limits]

- Combined problems are functions of earlier **problems**, so the right parts are always in reach. When only
  one part was known, a lab run passed 0.63 against 0.41; when none was, reading didn't help.
- One answer, four inputs, no actions. Untested on the grid and in the agent.
- Set by hand: 300 and 1,500 steps, the two error spans (~100 and ~500), half the circuits reading.
- Copies cost time at every step, though they don't learn.
- First versions of these rules were chosen on other seeds in temporary scripts.

## Reproduce [#reproduce]

| Results (`results/estimator/`) | From |
|---|---|
| `life-ways.json`, `life-parts.json`, `life-long.json` | `python scripts/life.py ways`, `parts`, `long` (2–3 minutes each) |
| `skills-tower.json`, `skills-kits.json` | `python scripts/skills.py tower`, `kits` |

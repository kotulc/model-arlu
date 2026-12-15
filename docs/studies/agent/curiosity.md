---
title: Curiosity
description: "Agents ask a second question: how much surprise follows if I do this? Surprise counts only as far as it exceeds the usual at that place, so luck gets boring. It opens the last unsolved tiny world. Rewarding progress itself doesn't work."
date: 2026-12-14
level: Agent
tags: [exploration, surprise, value, memory]
---

# Curiosity

`recall` was the one world of 14 that no agent learned. Circuits are left alone while their error falls
([growth](/studies/population/diversity#rule)); can the same signal, progress, tell agents where to go?

## Summary [#summary]

| Question | Answer |
|---|---|
| Why did `recall` fail? | Agents stood still. Walked to the ends, they learn it within 5,000 steps |
| Does rewarding progress help? | **No**: progress needs trials first, and an idle agent has none |
| What does? | **Surprise that wears off**: errors count only beyond what is usual at that place |
| Where does it belong? | In a question of its own, next to "how much reward follows?" |
| What does it bring? | `recall` 0 → **0.65** after 30,000 steps (88% of agents), `xgoal` 0.73 → 0.87 after 10,000 |
| Overall? | Mean of 14 worlds after 10,000 steps 0.82 either way. After 30,000 every world is solved by most agents |
| What does it cost? | `casino` 0.91 → 0.68, 0.77 after 30,000. About 1.6 times the run time |

## The rule [#rule]

| Part | Rule |
|---|---|
| Two questions | How much reward follows if I do this? How much surprise? |
| Choice | The best **sum** of the two answers, in the same units |
| Surprise | Squared error of the first answer, minus the usual one at this place; never below zero |
| The usual | One slow linear cell per action that reads the frame and follows the squared error (rate 0.001) |
| Looking ahead | Both questions: what follows now, plus 0.9 × what the leader expects next |

## Principles tested [#principles]

Screens of 12 to 48 agents per world, 10,000 steps, seeds not used in the results.

| Principle | If yes | If no | Result |
|---|---|---|---|
| **`recall` is a memory problem** | Better circuits | It is about what agents do | **No**: with direct walks all agents know the outcome, 100%. With wandering, 67% and none reliably |
| **More random moves are enough** | No new drive | A reason to go is needed | **No**: three times as many, or kept up three times as long, still 0.00 |
| **Progress is the signal everywhere**: reward what the present circuits know better than a frozen copy from 1,000 to 2,000 steps ago | One signal for growth and exploration | Exploration needs its own | **No**: `recall` 0.02, and others get worse. Circuits keep adapting to the present, so an old copy always looks worse: it measures keeping up, not progress |
| **Surprise drives exploration** | Simple | Luck attracts forever | Both: `recall` 0.68, `casino` 0.11 |
| **What is usual gets boring** | Luck is left alone | Boredom stops learning too | **Yes**: `recall` 0.51, `casino` 0.66. Three times faster boredom: 0.23 and 0.80 |
| **Usual is judged per place** | Needs a cell that reads the frame | One number is enough | **Yes**: with one number `casino` 0.28 instead of 0.67 |
| **Wanting to know is a question of its own** | Answers are summed | One mixed value | **Yes**: mixed in, `recall` 0.27 instead of 0.51 |
| **Curiosity looks ahead** | It plans a way to the surprise | Only the next step counts | **Yes**: without it `recall` 0.00 |
| **Surprise needs its own forecast** of the next reward | Three questions | The value's own error is enough | Enough: opens `recall` later (0.35 against 0.59 after 10,000 steps), equal after 30,000 (0.67 and 0.60) |

## Results [#results]

Last quarter of the run, 24 agents per world, seeds of [learning to act](/studies/agent/act). Random moves are included, so about
0.9 is the ceiling.

| World | Not curious | Curious | Never bored |
|---|---|---|---|
| `xor` | 0.91 | 0.91 | 0.91 |
| `walk` | 0.92 | 0.92 | 0.92 |
| `trap` | 0.86 | 0.86 | 0.86 |
| `goal` | 0.89 | 0.88 | 0.87 |
| `cue` | 0.88 | 0.82 | 0.82 |
| `key` | 0.90 | 0.89 | 0.89 |
| `swap` | 0.90 | 0.87 | 0.89 |
| `far` | 0.90 | 0.90 | 0.89 |
| `lure` | 0.92 | 0.92 | 0.92 |
| `recall` | 0.00 | 0.30 | **0.62** |
| `hidden` | 0.85 | 0.83 | 0.83 |
| `xgoal` | 0.73 | **0.87** | **0.86** |
| `noisy` | 0.89 | 0.88 | 0.89 |
| `casino` | **0.91** | 0.68 | 0.17 |
| **Mean** | 0.82 | 0.82 | 0.81 |

Curious, `all parts`:

| After 30,000 steps | Score | Agents above 0.35 |
|---|---|---|
| `recall` | 0.65 | 88% |
| `casino` | 0.77 | 100% |
| `hidden` | 0.85 | 100% |
| `xgoal` | 0.88 | 100% |

The same parts switched off as in earlier studies, all with curiosity (mean of 14 worlds):

| Case | Mean |
|---|---|
| All parts | 0.82 |
| Rewards × 0.01 | 0.83 (same within noise: rounding makes runs differ) |
| Room for copies | 0.84 |
| One circuit per question | 0.81 |
| Half of the circuits blind to the action | 0.82 |
| Next reward only | 0.76 |
| Single random moves | 0.74 |

## Insights [#insights]

| Insight | Where it fits |
|---|---|
| **Compare an error with what is usual, then act on the difference** | Circuits: no better than usual, so change. Agents: no worse than usual, so move on. The same comparison may replace the cell's tolerance |
| **Lack of progress is easier to use than progress** | Both rules say when to leave, not where to go |
| **An agent is a council of questions** | It sums answers about reward and surprise as a population sums its circuits, but with fixed equal weights so far |
| **Controls find bugs** | Before the first reward all actions looked equal and agents always went left. Only the case with single random moves showed it |

## Limits [#limits]

- How fast errors become usual (0.001) is set by hand: slower than learning, faster than a life.
- `casino` stays below the incurious agent even after 30,000 steps.
- The usual error is a linear cell reading one frame. Luck that depends on a combination or on the past wouldn't get boring.
- Curiosity can't start before the first reward: surprise is about values only.
- Not yet tested in the [planning agent](/models/agent) or on grids.

## Which principle next [#next]

| # | Principle | Test | If yes | If no |
|---|---|---|---|---|
| 1 | **Surprise replaces tolerance** (since tested: [no, but the jump does](/studies/circuit/tolerance)) | A cell counts an error only beyond its own usual one | The same comparison in cells, circuits, and agents | Tolerance belongs to the task |
| 2 | **A cell can hold its own value** | Stored amounts | Fills the gap between one step and forever | Loops are enough |
| 3 | **An agent learns how much each question counts** | Weights on the sum, as in a council | Curiosity fades by itself once reward is sure (`casino`) | Equal weights suffice |

## Reproduce [#reproduce]

`python scripts/act.py` → `results/agent/act.json` (about 20 minutes). The screens ran in temporary scripts.

---
title: Several Questions
description: "Some states can't be seen in one answer, and no number of circuits finds them. Populations that answer different questions about the same world, and read each other's last answers, do: machines with 6 hidden states go from about 2% passed to about 90%. If there is only one question, a population can add its own."
date: 2026-12-13
level: [Circuit, Population]
tags: [memory, recruitment, self-organization, circuits]
---

# Several questions about one world

A circuit that predicts one on/off answer remembers that answer well, but not what it doesn't show. With three or
more hidden states two of them look alike, and nothing tells the cells to keep them apart. Kept
[skills](/studies/population/skills#kits) don't help either. Code: `scripts/questions.py`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Do answers to other questions help? | **Yes, the largest gain so far**: 6 hidden states, 3 questions: 0.93 passed against 0.01 |
| Is it just more circuits? | No: nine times as many circuits with one question change nothing (0.05) |
| What if there is only one question? | The population adds its own: 0.50 against 0.05 with 6 states |
| Does that harm simple problems? | No: questions are added only while the answer is wrong |

## The rule [#rule]

Every population reads the **last answers of all others**, corrected by what really happened. Nothing else is
shared: no weights, no errors.

Example: a lamp cycles red, green, amber, off. "Is it on?" can't tell red from green. Next to a population that answers
"is it red?", it can.

## Questions from the world [#given]

Random machines: two inputs move a hidden state, both together reset it. 2 to 4 random yes/no questions per
machine, 8 circuits each, 24,000 steps; 30 unused seeds. In the test each group runs **on its own answers**,
without the truth. Share of questions passed:

| Hidden states | 2 questions: alone, shared | 3 questions: alone, shared | 4 questions: alone, shared |
|---|---|---|---|
| 3 | 0.88, **1.00** | 0.88, **1.00** | 0.88, **1.00** |
| 4 | 0.38, **0.92** | 0.41, **0.93** | 0.65, **1.00** |
| 6 | 0.02, 0.28 | 0.01, **0.93** | 0.03, **0.87** |
| 8 | 0.00, 0.00 | 0.00, **0.70** | 0.00, **0.83** |

It works once the answers together tell most states apart: two yes/no answers separate four states, three
separate eight. For comparison, a network of 12 memory cells (GRU) trained the usual way, by errors sent
back through time, passed 0.1–0.9 with 6 states and one question in a lab run.

## Its own questions [#own]

With one question only, a population can ask others that it can check by itself one step later:

> "What will the answer be next, **if** these inputs are on and those are off?"

| Part | Rule |
|---|---|
| When | Every 1,500 steps, only while the real question is still answered wrong |
| What | A random condition on 1 to 3 inputs |
| Who | 8 new circuits per question; they learn only when the condition comes true |
| How many | Up to 8. After that the one answered worst starts anew with another condition |
| Sharing | All read all last answers |

40 unused seeds; 48,000 steps for machines, 12,000 for the twelve puzzles. Share passed:

| Problem | One question, 8 circuits | One question, 72 circuits | **Own questions** | Questions added |
|---|---|---|---|---|
| 3 states | 0.85 | 0.93 | **0.95** | 1.4 |
| 4 states | 0.53 | 0.62 | **0.85** | 3.2 |
| 6 states | 0.05 | 0.05 | **0.50** | 7.3 |
| 8 states | 0.00 | 0.00 | **0.10** | 7.9 |
| Twelve puzzles, mean | 1.00 | 1.00 | 0.99 | 0.3 |

| Finding | Evidence |
|---|---|
| The condition is what helps | "What comes next?" without an "if": no gain in the lab (0.52 against 0.51) |
| It has to pin down the whole input | Conditions on one of the two inputs: no gain (0.50). On both: 0.73 |
| So the worst question is replaced | Vague questions can never be answered well, so selection by error removes them. This is the same rule as for circuits |
| Asking without need hurts | Questions from the start: count to 3 falls from 1.00 to 0.40 |

## What it means for the model [#meaning]

| Level | Use |
|---|---|
| Population | More different questions are worth more than more circuits for one |
| Agent | "What will I see if I do this?" is such a question, and the world answers it every step. Predicting all of a frame, not just the reward, should help with hidden states |

## Limits [#limits]

- Small machines with two inputs. With many inputs a random condition rarely pins down the whole input, so own
  questions will need a better way to pick conditions.
- Every question costs 8 circuits.
- The truth must arrive at every step, as in all puzzles here.
- Not yet joined with [kept skills](/studies/population/skills), nor tried in the agent.
- The rules were chosen on other seeds in temporary scripts; numbers marked "lab" come from those.

## Reproduce [#reproduce]

| Results (`results/estimator/`) | From |
|---|---|
| `questions-given.json`, `questions-own.json` | `python scripts/questions.py given`, `own` (about 4 minutes each) |

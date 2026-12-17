---
title: Module
description: "Predicting, remembering, and acting with one module and one set of rules: an action's value is just another question. What each test was meant to teach, what it taught, and which principles to study next."
date: 2026-12-13
level: [Circuit, Population, Agent]
tags: [circuits, recruitment, selection, value, self-organization]
---

# Module

The circuit existed three times: for predicting, for acting, and for populations that keep and share. Now there is
one: `arlu/circuit.py`. Follows [skills](/studies/population/skills), [questions](/studies/population/questions), and
[acting](/studies/agent/act). Since then the [council](/studies/population/council) answers instead of the most accurate circuit.

## Summary [#summary]

| Question | Answer |
|---|---|
| Can one module predict, remember, and act? | Yes. Level with the three earlier versions on the same seeds, except slightly behind in long lives ([table](#results)) |
| Is acting a separate skill? | No. "How much follows if I do this?" is a question like any other |
| Do kept copies and shared answers work together? | Yes: three hidden-state machines that return: 0.99 passed with both, 0.94 with shared answers only, 0.26 with copies only |
| Is one set of defaults enough? | Almost. Two settings belong to the **question**: how exact an answer must be, and whether it is used to choose |

## The module [#parts]

| Call | Does |
|---|---|
| `Population(shape, questions, actions, circuits, room)` | 8 circuits per question by default; `room` for kept copies |
| `step(x, a)` | Answers to all questions for frame `x` under action `a` |
| `ask(x)` | The answers for every action, without taking a step: to choose one |
| `correct(truth, known)` | Every circuit learns, for the questions whose truth is known |
| `twin(rest)` | A copy that can imagine ahead, or be tested from an empty memory |

Circuits differ in wiring, learning rate (0.35–1), and tolerance (0.8–1.6 × the question's). Everything else is the
same for all.

## Principles tested [#principles]

Each test asks about a principle, so both outcomes teach something.

| Principle | If yes | If no | Result |
|---|---|---|---|
| **Acting is predicting what follows** | One module, one rule | Acting needs its own circuits | Yes: 13 of 14 worlds, as before |
| **Being right is enough to choose** | Select choosers by error alone | Choosing needs something more | **No.** Circuits blind to the action can be right and still can't tell choices apart: worlds fall from 0.80 to 0.31 |
| **"Good enough" is universal** | One tolerance | It belongs to the question | **No.** On/off answers want 0.25; values want 0: a tolerance of 0.25 costs 0.10 in the worlds, none at all left catch's ball at 0.39 in a screen |
| **Skills and shared answers add up** | Both always on | Choose per problem | Yes, in hidden-state worlds that return |
| **Fresh circuits beat experienced ones** | Keep replacing the worst | Renewing cells is enough | Yes: 0.04–0.05 ± 0.01 more problems passed, 120 lives. Nearly all on combined problems (0.52 → 0.58 and 0.54 → 0.65 in two runs): old circuits were wired before the copies existed |
| **Innate variety matters** | Draw traits | Fix them | Yes, as insurance. Drawn tolerances don't beat the best fixed one, but that differs by problem ([below](#tolerance)). No for the spread of first weights (+0.01 ± 0.01) |
| **Trust should build slowly** | Judge speakers over 500 steps | 100 are enough | No difference (−0.01 ± 0.01) |
| **Thoughts shared, conclusions separate** | Hidden cells serve all actions | Separate throughout | Tie overall: better with two cues (`xgoal`), worse with a hidden key |
| **Sampling inputs leaves use to decide** | Cells read few inputs | Read broadly | No gain at any share; much worse at 15% |
| **Knowing more about the world helps to choose** | Agents should predict everything | Predict only what pays | **Not shown.** Extra questions lifted `xgoal` 0.59 → 0.86, but so did reading the cues twice (0.85). The gain was how loud the cues were, not what was known |
| **Keeping skills helps while acting** | Copies on by default | Only for problems that return | Neutral: 0.81 against 0.80 |

## Results [#results]

Unused seeds, one recipe.

| Test | Earlier version | Module |
|---|---|---|
| Twelve puzzles, share passed | 0.98 (other seeds) | 0.99 |
| Lives of 20 problems, 60 lives: passed | **0.80** | 0.75 |
| Passed after the first 1,000 steps of a problem (rerun with the current module) | — | 0.51 |
| 14 tiny worlds, mean | 0.80 | 0.80 |
| Same, rewards × 0.01 | 0.81 (other seeds) | 0.80 |
| Catch: paddle, ball | 0.98, 0.84 (24 circuits) | 0.98, 0.83 (16 circuits) |

| Hidden states | 2 questions | 3 | 4 |
|---|---|---|---|
| 4 | 0.98 | 0.96 | 0.99 |
| 6 | 0.20 | 0.97 | 0.93 |
| 8 | 0.00 | 0.63 | 0.97 |

Three machines of 4 states with 3 questions each, then the same three again, without notice:

| Rerun with the current module | First visit: passed | Second visit: passed after 1,000 steps | Passed |
|---|---|---|---|
| Neither | 0.26 | 0.03 | 0.27 |
| Kept copies | 0.29 | 0.10 | 0.26 |
| Shared answers | 1.00 | 0.77 | 0.95 |
| **Both** | **1.00** | **0.92** | **1.00** |

Acting, with parts changed (mean of 14 worlds, 24 agents each, 10,000 steps):

| All parts | Scale by hand | Single random moves | Next reward only | One circuit | Room for copies | Half blind to the action | Tolerance 0.25 |
|---|---|---|---|---|---|---|---|
| 0.80 | 0.65 | 0.68 | 0.71 | 0.78 | 0.81 | 0.31 | 0.70 |

## One tolerance or many? [#tolerance]

Same seeds for every column. No fixed value is best or tied everywhere; the draw never falls far behind.

| Problem | 0.25 | 0.3 | 0.4 | 0.5 | Drawn, 0.2–0.4 |
|---|---|---|---|---|---|
| Puzzles | **1.00** | 0.98 | 0.98 | 0.91 | 0.98 |
| Several questions | 0.93 | 0.94 | 0.92 | 0.81 | **0.94** |
| Lives | **0.76** | 0.73 | 0.66 | 0.55 | 0.75 |
| Catch, ball | 0.74 | 0.81 | **0.83** | 0.76 | 0.82 |

## Corrections [#corrections]

| First conclusion | What was wrong |
|---|---|
| Replacing whole circuits is needless once cells renew | Screens of 20 and 60 lives showed +0.01 and +0.02, called a tie. On the same seeds as the earlier engine the gap was 0.05, confirmed on 120 more |
| Only the learning rate needs variety | Catch stayed 0.07 behind the earlier engine until tolerances were drawn too |
| Drawn tolerances win by their variety | A control with fixed values showed the **level** matters; variety only saves knowing it |

Two lessons: compare a simplification with the earlier version **on the same seeds** before adopting it, and give every
gain a control that could explain it more simply.

## What it means in general [#insights]

| Insight | Seen in | Place in the model |
|---|---|---|
| **Everything is a question; the world or the agent's own forecast gives the answer** | Predicting, remembering, valuing | Agent: several questions to one kind of population |
| **Accuracy selects who is right, not who is useful** | Blind circuits; extra knowledge that didn't help to choose | Population: the missing rule. Usefulness is measured inside a circuit (use of cells), but not between circuits |
| **Growth is what lets the new build on the old** | Replaced circuits carry the gain on combined problems | Population: turnover and memory need each other |
| **Variety is insurance**: it replaces knowing the right setting, it doesn't beat it | Tolerance and learning rate, against spread | All levels: the test for what may become a trait |
| **How loudly a signal is heard matters as much as what it says** | Cues read twice; automatic scaling | Cell: nothing adjusts this yet |

## Which principle next [#next]

| # | Principle to study | Test | If yes | If no |
|---|---|---|---|---|
| 1 | **Useful, not only right**: what others use should decide what is kept and who is replaced | Credit circuits by how much their readers and the choices rely on them; copies in long lives, values in worlds | One rule, use, for cells, circuits, and copies | Error is enough; usefulness stays inside circuits |
| 2 | **Attention as gain**: inputs that matter get louder | One learned loudness per input, shared by a population; `xgoal`, catch's ball | A local form of attention; helps small objects and rare cues | The doubled cue was a quirk of `xgoal` |
| 3 | **Knowing helps to plan, not to react** | The same extra questions, used to imagine ahead with `twin` | World knowledge earns its place in the planning agent | Predict only what pays |

The first is the most general: it would replace several hand-set rules at once.

## Limits [#limits]

- `recall` stays unsolved: agents that never see the reward have nothing to learn from. Opened since by
  [curiosity](/studies/agent/curiosity).
- In long lives the module is 0.04 ± 0.02 behind the earlier engine. Closed since by the [council](/studies/population/council#results).
- `xgoal` is learned late: 0.46 after 10,000 steps, 0.87 after 30,000. Sixteen circuits helped in a screen (0.67).
- The number of circuits is set by hand: 8, but 16 on the grid.
- [Own questions](/studies/population/questions#own) are not in the module yet.
- It runs on the CPU (numba). The earlier torch version could have used a GPU, but never did.
- The page dashboards run the same circuit, but still draw and prune populations as in `scripts/crowd.py`.
- Principles without a script in the table below were tested in temporary screens on other seeds.

## Reproduce [#reproduce]

| Results | From |
|---|---|
| `results/estimator/recipe-*.json` | `python scripts/recipe.py puzzles`, `life`, `questions`, `joint`, `catch` |
| `results/agent/act.json` | `python scripts/act.py` |
| `results/agent/actors.json` | `python scripts/actors.py`: the earlier agent |

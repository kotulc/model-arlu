---
title: Population
description: "Many circuits or pools asked the same question. All learn from every step and the most accurate answers. How members are chosen, kept, dropped, and recruited, and how they build on each other."
level: Population
---

# Population

A population is many members asked the same question. All of them learn from every step; the one that
has been most accurate lately answers. Reliability comes from here, not from any single
[circuit](/models/circuit).

| At a glance | |
|---|---|
| Members | 8 circuits per question (16 on grids), or 4 pools of cells in the [agent](/models/agent) |
| Learns | Circuits: every member, from the same step, whoever answered. Pools: [the winner at each place](#kinds) |
| Answers | Circuits: a learned weighted sum of all members, the [council](/studies/population/council). Pools: the member with the least recent error |
| Adds to the circuit | Reliability, specialization, and adapting to change |

## One step [#step]

| Order | What happens |
|---|---|
| 1 | Every member reads the same frame and gives its answer |
| 2 | Circuits: the **council**, one cell that reads all members, answers. Pools: the member with the least recent error |
| 3 | The true answer arrives and **every** member corrects itself |
| 4 | Every 300 steps the worst old circuit that is wrong and [stuck, or has copies to build on](/studies/population/diversity#rule), starts anew, unless it leads |

Accuracy is tracked over about 100 steps (500 before a copy is kept). For the value of actions the
"true answer" is partly a forecast. There the **leader**, the member with the least recent error, makes it: a council that
follows its own forecast goes astray ([study](/studies/population/council#principles)).

## Who stays [#strategies]

| Strategy | Use when | Evidence |
|---|---|---|
| **Replace the worst once it is stuck** | The default. With kept copies, as soon as it is wrong | `xgoal` 0.44 → 0.75, catch's ball 0.81 → 0.89 ([study](/studies/population/diversity#results)) |
| Keep all | Values: their errors are too small to trigger a replacement | Acting: 0.81 |
| Prune slowly, to one or a few | Compute matters | Acting, to one: 0.81. [Puzzles](/studies/circuit/rules#results), to four: 98% |
| Prune, then restart the worst | Predicting a world that changes | [0.76 against 0.72](/studies/population/prune#change). No help for acting |
| **Also keep frozen copies of the best, as inputs for the rest** | Problems return or build on each other | [80% passed against 64%](/studies/population/skills#life). See [below](#build) |
| Prune quickly | Never | Good circuits are dropped before they learn the hard part |
| One member | Simple problems | Acting: 0.77. Puzzles: 89% of starts |

## Building on each other [#build]

Two ways for circuits to use what others know. Both pass on **answers** only, never weights or errors.

| | Kept skills | Several questions |
|---|---|---|
| Who is read | Frozen copies of circuits that solved earlier problems | Live populations that answer other questions about the same world |
| When added | The best is good enough, and no copy is that good now | The world asks, or the answer stays wrong: then the population asks itself "what comes next, if …?" |
| Who reads | Half of the learning circuits; the rest work from the inputs alone | All |
| Gives | Depth: skills made of skills, 93% passed at level six against 26% | Hidden states: 6 states 0.93 against 0.01 |
| Doesn't help | Unrelated problems, hidden states | Problems without a hidden state |
| Study | [Skills](/studies/population/skills) | [Questions](/studies/population/questions) |

| Useful patterns so far | Where they come from |
|---|---|
| Two-input logic, delays of 1–3 steps | Kept skills: the parts that larger problems are made of |
| State | Not from copies. A circuit's own state, sharpened by answers to other questions |
| Specialists | Nobody names them: error decides who answers, use decides which cells stay |

## Two kinds of population [#kinds]

They grew from separate studies and have not been combined. **This is the main gap at this level.**

| | Circuits | Pools |
|---|---|---|
| Member | A small random circuit | One kind of cell, repeated at every pixel |
| Winner | One per output channel, for the whole frame | One per place or object |
| Who learns | Every member | Where something is happening, only the winner there |
| Result | One member learns everything | Members split the work: one per motion, without labels |
| Forgetting | All relearn when the world changes | A member that works can be held while a new one learns |
| Strong at | Logic, memory, hidden state | Several things happening at once |
| Used in | Puzzles, tiny worlds | The agent's world model |

## How members specialize [#specialize]

Tested on pools of cells.

| Mechanism | Rule | Evidence |
|---|---|---|
| Fair competition | At each place the least recent error wins. For learning, a pool's error is multiplied by its share of past wins, so one pool can't take everything | 10 of 10 seeds split two motions, against 3 of 10 ([study](/studies/population/pools/local)); four motions 0.75 against 0.30 for one pool ([study](/studies/population/pools/template)) |
| Recruiting on surprise | When every pool is surprised for a while, a new one learns; redundant ones are merged | Exactly 3 pools for 3 actions, without labels ([study](/studies/population/pools/recruiting)) |
| Holding | A pool whose surprise jumps stops learning, and another takes over | Both regimes kept: 0.82 against 0.36–0.39 ([study](/studies/population/pools/holding)) |
| Routing by surprise | The least surprised pool answers, which also says which situation this is | Right pool 95–99.6% of the time ([study](/studies/population/pools/recruiting#compact)) |
| Blending | A layer of cells reads all pools instead of picking one | Equal or better in most settings ([study](/studies/population/pools/template)) |
| Competition and depth | Pools compete on top of shared hidden layers | 0.70 where each alone fails ([study](/studies/population/pools/competition)) |

## Banks of pools [#banks]

`Bank(n, P, M, groups)` holds M pools of P cells in one layer, all reading the same inputs.

| Method | Use |
|---|---|
| `estimate(X, slots)` | Estimates of chosen pools |
| `step(X, T, learn)` | Every pool learns in one call; targets and gates per pool or shared |
| `vary(m, scale)` | Randomize pool m's traits |
| `clone(src, dst)` | Pool dst becomes a varied copy of src |

## Code [#code]

| File | Role |
|---|---|
| `arlu/circuit.py` | `Population`: `step`, `ask`, `correct`; kept skills and shared answers included ([study](/studies/population/module)) |
| `archive/arlu/bank.py`, `routed.py` | Pools, and their fair competition (archived) |

## Open [#open]

| Question | Why it matters |
|---|---|
| One winner per place for circuits | Would join the strengths of both kinds |
| One reason to grow instead of two | Stuck, or copies to build on: both are needed so far |
| When to drop a kept copy | Copies pile up: about 50 in 60 problems |
| Both in the agent | Curiosity between two populations gave no net gain ([study](/studies/agent/act#two)); shared answers are untested there |
| Set by hand | Number of members and copies, pruning interval, how long accuracy is tracked |

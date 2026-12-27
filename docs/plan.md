---
title: Plan
description: "What comes next for the unit: a baseline that can be rerun, quicker growth, above all with a single run, reward as a forecast, then acting in four tiny worlds. How each step is done and judged."
---

# Plan

From 2026-12-25. [The unit](/models/unit) solves puzzles and forecasts scenes; the goal of this plan is to let it **act**. One gap
comes first: growth is slow, above all when there is only one unit. How the unit was built:
[finished plan](/archive/unit-plan).

## Steps [#steps]

| # | Step | Passes if | Runs on |
|---|---|---|---|
| 1 | **[Baseline](#baseline).** Every score of the unit from a saved command | The [score table](/overview#scores) is reproduced within 0.02 on new seeds, or corrected | Code: laptop. Runs: GPU |
| 2 | **[Quicker growth](#growth).** Compare with and without a part on the same step | See [pass marks](#marks) | Code and small checks: laptop. Rest: GPU |
| 3 | **[Reward as a forecast](#reward).** Decide how a node holds a value | It forecasts the reward of a fixed policy in `walk`, `trap` and `casino` | Laptop, small |
| 4 | **[Acting](#acting).** Four tiny worlds, one at a time | Within 0.05 of the circuit agent in each | GPU, or long CPU runs |

Step 1 is done. Step 2 is done for what it can bring now: see [settings now](#final). Next is step 3.

## 1. Baseline [#baseline]

**Done 2026-12-26.** `python scripts/baseline.py` runs every score below and saves it with its command to
`results/unit/baseline.json`: 73 runs on new seeds, no failures.

| Score | In the docs before | Baseline | |
|---|---|---|---|
| 12 of 14 puzzles | 1.00 | 1.00, 3 seeds each | Holds |
| Majority | 0.92 | 0.90 (0.94, 0.82, 0.94) | Holds, but seeds differ widely |
| Mazes | 0.98 | **0.94**, 12 seeds | Corrected: 11 seeds at 0.94 to 0.99, one at 0.65 |
| Hold, delay 5, recall | 1.00 | 1.00, 12 seeds each | Holds |
| First of two tasks kept | 0.89 | **0.84**, 12 seeds | Corrected: 8 seeds at 1.00, four at 0.47 to 0.56 |
| Shapes, 1 / 8 steps | 0.725 / 0.244 | 0.731 / 0.246, 2 seeds | Holds |
| Shapes, scene setting | 0.748 / 0.278 | 0.753 / 0.278, 2 seeds | Holds |
| Graphs, 1 / 8 steps | 0.387 / 0.079 | 0.391 / 0.075, 2 seeds | Holds |
| Video, scene setting, overlap 1 / 10 steps | 0.543 / 0.097 | 0.551 / 0.108, 1 seed | Holds |
| Video, common setting, overlap 1 / 10 steps | Not given | 0.499 / 0.089, 2 seeds | New |
| Video, error after 10 steps, without / with making | 192 / 1,252 | 183 / 1,090, 1 seed | Same finding, now with a record |

Both open questions of the baseline are answered: [why one maze seed in 12 fails](#mazes), and [why a first task is lost](#keep).
The other old number for video with free making (2,478) was not rerun.

| Test | Guards |
|---|---|
| Without making, a step keeps the total of all values | Moving |
| A lesson for one node leaves the weights alone where nothing was asked | Learning from known truths only |
| The same seed gives the same result | Reruns |
| A part that is off changes nothing | Growth |
| A part that helps is kept, with 1 run and with 32 | Growth |

## Settings now [#final]

**2026-12-27.** What the tests below led to, checked on the seeds of the baseline (`results/unit/keep.json`, 73 runs, no failures):

| | Baseline | Now |
|---|---|---|
| 12 of 14 puzzles | 1.00 | 1.00 (`last` 0.99) |
| Majority, 3 seeds | 0.90 | **0.99** |
| Mazes, 12 seeds | 0.94, worst 0.65 | 0.96, **worst 0.94** |
| Answers to questions without one (`far`) | 0 | 0 |
| Hold, delay 5, recall | 1.00 | 1.00 |
| First of two tasks kept, 12 seeds | 0.84 | **1.00** |
| Shapes, 1 / 8 steps | 0.731 / 0.246 | 0.736 / 0.246 |
| Graphs, 1 / 8 steps | 0.391 / 0.075 | 0.403 / 0.082 |
| Video, overlap 1 / 10 steps | 0.499 / 0.088 | 0.535 / 0.112 |
| Video, error after 1 / 10 steps | 76 / 186 | 68 / 193 |
| Computing time of all puzzles | 14.3 hours | **1.5 hours** |

The baseline's time includes other work on the same machine. The settings were chosen on some of these same seeds; scenes have 2 seeds. After this check one line was
rewritten for speed, equal but for rounding; forgetting was rerun with it (0 of 32), the rest was not.

**One setting for all.** Scenes and puzzles now use the same unit. Only the lessons of puzzles differ:

| Setting | Where | Why |
|---|---|---|
| All rounds from the start | All | Growing them [stops too early](#mazes) at times; scenes score the same (`one-setting.json`) |
| Tally on trial (`--tally 1`) | All | Majority; scenes never keep it, but pay about 14% more time per step for the trials |
| Taught inputs hold back (`--keep 0.5`) | All | [Forgetting](#keep) |
| Hidden inputs in 1 of 4 lessons (`--hide 0.25`) | Puzzles | [Doubt has to be taught](#doubt) |
| Stop once solved (`--done 0.998`) | Puzzles | Most puzzles need 150 to 1,000 steps, not 3,000 |
| Growth: today's rule | All | The same-step rule (`--same 1`) is for **one run**, where today's fails |

**Removed from the unit:** growing rounds one by one (`--deepen`), the record of moves (`--trail`, still in the earlier scene model) and `--shy`. No score used the last two.
**Tried to remove, but needed:** the falling learning rate and the division by use, both for mazes ([tests](#keep)); the second growth rule, for one run.

- **Stopping has two traps.** Every kind of answer must be right by itself: in `move` most places are dark, and a unit that got every lit one wrong
  passed. And tests are answered by averaged weights, which lag by about 500 steps: they take over what is learned.
- **Faster code:** corrections nobody reads are not computed, sums over links have a direct slope, and inputs' use is counted with one copy less.
  Scenes learn 21% faster on the GPU, small puzzles 11 to 18% on a CPU (measured before the last of the three).

## 2. Quicker growth [#growth]

**The problem.** A part on trial works in a random half of the runs at each step. Every run is compared with its own usual error, so
steps with the part are set against *other* steps without it. That works with one run too, but steps differ in difficulty, and with
few runs it takes many of them to see a small gain. Rounds are judged better: the last round against the one before it, on
the **same** step.

> Corrected 2026-12-26: an earlier version of this page said that one run can never grow. That was a misreading of the code; a test showed it.

**The approach: judge every part the way rounds are judged.**

1. **Learn.** Each step a coin decides whether the part on trial is used. That version answers, learns and is remembered. So
   the weights stay used to working with and without it.
2. **Compare.** In the second half of a trial, the same step is also computed the other way, from the same memory and
   without learning. The gain is the error without the part minus the error with it.
3. **Grow.** All parts of a kind are tried at once. They stay if the mean gain is above two standard errors, twice in a row. If not, the
   next trial takes twice as long.
4. **Trim.** After every success, the last half of the kept parts is on trial. They go if twice in a row they don't pay and help no more
   than the time before. If they pay, half as many are tried, down to one. Growing and trimming then take turns, each time for longer.

With several runs, the gain of a step is the mean over runs. So one rule serves one run or many, and could replace both of
today's rules.

### Why this one [#why]

`python scripts/one_run.py`, 2026-12-25: one stream, one simple reader, a chain of copies on trial by today's schedule, 40 seeds,
3,000 steps, up to 30% wrong truths, in waves.

| Compare the part with | No copy needed: none kept | 3 copies needed: grown | Median step |
|---|---|---|---|
| Other steps, taking turns (today) | 40 of 40 | 40 of 40 | 600 |
| **The same step, both ways** | 40 of 40 | **40 of 40** | **250** |

- Without wrong truths, both rules take 200 steps, and the same-step rule kept a needless copy in 1 of 40 runs.
- It also kept fewer copies: 4.1 on average against 4.8, where 3 are needed.
- The same idea already grew copies on one stream in an earlier [study](/studies/cell/composition#memory), 36 of 36.
- **This is a check of the rule, not of the unit.** The reader has one layer and no neighbors, levels or rounds.

### Results in the unit [#first]

2026-12-26, branch `same-step-growth`. Memory streams learned from **one run**, 4 new seeds, 2,400 steps (`scripts/grow_check.py`; today's
rule: 1,200 steps, other seeds). Solved means 0.95 on a fresh stream.

| | Today's growth | Same step: solved | Copies kept at the end | Copies needed |
|---|---|---|---|---|
| Recall | 0 of 4 | 4 of 4 | 6, 6, 6, 3 | 1 |
| Delay 5 | 0 of 4 | 4 of 4 | **5, 5, 5, 5** | 5 |
| Delay 3 | Not run | 4 of 4 | 3, 3, 3, 3 | Some: 0.88 and 0.94 without (2 seeds) |

**The tally on trial** (`--tally 1`), 16 parallel runs, 1,500 steps:

| Mean (each seed) | No tally | **On trial** | Tally kept | Always on (first 2 seeds) |
|---|---|---|---|---|
| Majority, tree | 0.68 (0.69, 0.67, 0.68, 0.70) | **0.83 (0.78, 0.84, 0.87, 0.82)** | 4 of 4 | 0.95 |
| Majority, ring | 0.74 (0.75, 0.77, 0.67, 0.79) | **0.90 (0.90, 0.90, 0.85, 0.95)** | 4 of 4 | 0.97 |
| Mazes | 0.81 (0.83, 0.90, 0.74, 0.75) | **0.81 (0.85, 0.91, 0.72, 0.74)** | 2 of 4 | 0.65 |

The first two seeds without the tally ran with an earlier version of the rule, without the price. **Mazes no longer suffer;** majority gains, but
less than with the tally always on.

What making it work took, each found by a run that failed:

| Lesson | What went wrong without it |
|---|---|
| **Try all parts at once** | Where only the fifth copy helps, the first four look useless: delay 5 solved by 1 of 4 |
| **A kept part has a price** (0.02 of error per unit of value) | A spare copy helps by 0.004, a needed one by 0.35 to 0.58; both are far beyond chance. *Significant is not worthwhile* |
| **What is still getting better stays on trial** | The tally was thrown out again before the unit had learned to use it, on 2 of 4 seeds |
| **Few runs go without a kept part** (1 in 8) | With half of the runs, repeated trimming slowed learning: tree 0.71 instead of 0.83, fewer rounds grown |

**Open**

- Copies of the same thing share the work, so each seems worth its price: recall keeps up to 6 where 1 is enough (2 seeds).
- On trial, the tally comes later than when it is always on; the gap at 1,500 steps may close with more. Not run.
- The price was chosen on these tasks. Scenes, many runs and time are not run yet.

### The full comparison [#full]

2026-12-26, `--same 1 --tally 1` on the seeds of the baseline (`results/unit/grown.json`, 71 runs). Scenes: 2 seeds each.

| | Today's growth | Same step, tally on trial |
|---|---|---|
| Memory streams, 11 of 14 puzzles | 1.00 | 1.00 (`last` 1.00, 1.00, 0.99) |
| Majority, 3 seeds | 0.90 | **0.95** |
| Mazes, 12 seeds | 0.94, one at 0.65 | 0.93, one at 0.84; 9 seeds are a little lower |
| First of two tasks kept, 12 seeds | 0.84 | 0.79 (5 seeds lose it instead of 4) |
| Graphs, 1 / 8 steps | 0.391 / 0.075 | 0.396 / **0.097** (0.108, 0.086); making kept on 1 of 2 |
| Video, 1 / 10 steps | 0.499 / 0.088 | 0.503 / 0.092 |
| Shapes, 1 / 8 steps | 0.731 / 0.246 | 0.728 / 0.243 |
| Shapes, scene setting | 0.752 / 0.278 | 0.746 / 0.273 |
| Answers to questions without one (`far`) | **0** | **0.79** |

**Not yet the default.** It fails two pass marks: all four runs on shapes kept two levels that bring nothing, and scenes took 17 to 80% longer. And it
broke "don't know".

### Doubt has to be taught [#doubt]

`far` asks for the value at the end of a chain; a test also asks it where the ends hold nothing. No lesson ever does, so the doubt there is a
by-product. A node answers below a doubt of 0.03:

| `far`, seeds 2000 and 2001 | Steps | Doubt in the last round | Answers anyway |
|---|---|---|---|
| Today's growth | 6,000 | 0.12, 0.10 | 0, 0.01 |
| Same step + tally | 3,000 | Not saved | 0.79, 0.77 |
| **Same step + tally, some nodes hidden in 1 of 4 lessons** (`--hide 0.25`) | 3,000 | **0.39, 0.45** | **0, 0** |

- Right answers stay at 1.00 in all of them.
- It is not the number of rounds, and it also happens where the tally isn't kept. Why the new growth makes the unit surer is not known.
- Today's growth was expected to break as well with longer training. It did not: its doubt stays near 0.1 over 6,000 steps.

Hidden inputs on the other puzzles, 3 seeds each: `end`, `asked`, `logic`, `rule` and `match` stay at 1.00, majority 0.96 (0.95 without), mazes 0.91
(0.94 without). The unit thinks longer before it answers: `end` takes 5.3 rounds instead of 2.3.

### Why useless levels stayed [#fix]

On shapes, levels lower the error by 0.0003 per unit of value; a kept part has to save 0.02. But new parts were free, so levels were added, thrown out for
their price, and added again. Since 2026-12-27, parts that were thrown out pay their price to return, and long trials make no more comparisons
than the first. First run on shapes (seed 2000): no levels kept, 0.731 / 0.247, 1,363 s instead of 2,497 s.

### The twin learning rate [#twin]

`--pace 2`: a learning and a slowly following set of weights are compared on the same step; the better one is continued, at half or twice the rate.
**Rejected.** With the new growth, seeds as above:

| | Today's rate rule | Twin |
|---|---|---|
| Majority, 3 seeds | 0.94, 0.96, 0.94 | 0.93, 0.97, 0.97 |
| Mazes, 4 seeds | 0.93, 0.93, 0.94, 0.95 | 0.94, 0.92, 0.84, **0.63** |
| First task, after a tenth as long again on it (`back`), 12 seeds | **1.00** | 0.79 |

### Why mazes fail [#mazes]

Rounds are added one by one, while the last one lowers the error. Some runs reach a point where one more round brings nothing yet, and stay there: a
traced run stopped at 3 rounds and scored 0.65; one that grew to 7 scored 0.98. Which seed fails changes with rounding, so few seeds say little.
A high learning rate at the end goes with failing (15 of 17 runs), but the trace shows no jump of the rate: it is a symptom.
With all 7 rounds from the start (then `--deepen 0`, now the only way), 3,000 steps:

| | Rounds grown | All rounds from the start |
|---|---|---|
| Mazes, today's growth, 8 seeds | 0.92, worst 0.65 | **0.98, worst 0.95** (43% more time) |
| Mazes, same step + tally, 8 seeds | 0.94, worst 0.87 | 0.95, worst 0.87 |
| The same, kept parts rest between removal trials | | 0.94, worst 0.82; 6 seeds at 0.96 to 0.98 |
| Majority, same step + tally | 0.95 | **0.98**, 4 seeds |
| `far`: right / answers without a question, same step + tally | 1.00 / 0.79 | 0.95 / 0.96; with hidden inputs **1.00 / 0** (4 seeds) |

One run failed in another way: its error jumped to 11.6 within 200 steps at the full rate and stayed there.

**Examples per step** (rounds grown, 4 seeds): 16 is right. Mazes 0.95; with 8 examples 0.84, with 4 0.80, with 64 and half the steps 0.74.

### What forgetting is [#forget]

When the first of two tasks is lost, the unit gives the *second* task's answer to every question: the affected seeds score the same to three digits under
all rules tried (0.508, 0.473, 0.519), the share where the two tasks happen to agree. So the new task overwrites the old one, although an input says which is
asked. No global learning rate rule tried changes that.

### Sparing what was learned [#keep]

2026-12-27, on by default (`--keep 0.5`). Each input of a map keeps one number: how much it was taught so far. The least taught of the inputs in
use move most, the others less, by how much more they were taught. The step as a whole keeps its size. So a new task goes to the inputs that are
new with it, such as the light that says "second task". Nothing is replayed, and no error travels further than before.

Raw output: `results/keep/`. Two tasks, one after the other, 32 runs each (8 seeds, 4 groups). All runs learned both tasks. Shapes: 300 steps, one seed, only comparable with
each other.

| | First task lost | Mazes, 4 seeds | Shapes, 1 / 8 steps |
|---|---|---|---|
| Without | 12 | 0.95 | 0.693 / 0.185 |
| Taught inputs hold back fully (1), step gets smaller | 0 | **0.98** | 0.651 / **0.118** |
| The same, step keeps its size | 0 | 0.96 | 0.687 / 0.152 |
| **Half (0.5), step keeps its size** | **0** | 0.96 | 0.701 / 0.182 |
| Fully, but not in the map that moves values | **14** | 0.98 | 0.686 / 0.183 |

- **In this memory task, forgetting happens in the map that moves values.** Leave it out, and forgetting is back.
- **A fixed strength does not work.** Steps divided by the root of all past ones also kept every first task, but most puzzles were no longer
  learned: look-ups 0.49, motion 0.00.
- **It does not replace the other two rules.** With the smaller step, mazes fall to 0.78 without the falling rate (half strength), and to 0.94 or 0.85
  if the division by use is off or complete (full strength).
- Slower steps on direct inputs (17 to 20 of 32 lost) and fewer active features (13 to 14) did not help.
- **One run** still grows its memory: recall and delay 5 solved on 6 of 6 seeds each, with and without the rule.
- Tested on one pair of tasks, where an input tells which is asked. Without such an input nothing could keep them apart.

### In the code [#code]

Built on 2026-12-26 in `scripts/unit.py`, off by default (`--same 1`).

| Where | What |
|---|---|
| `Size` | The trials: growing, trimming, verdicts. The earlier scene model keeps its own `Trial` |
| `Unit.compare` | The last step once more the other way, for each kind on trial; memory, tape and weights stay as they are |
| `Unit.mask` | Which runs use which parts: levels, copies, making, tally |
| Removed 2026-12-27 | Growing rounds one by one (`--deepen`): all rounds are there from the start |

### Pass marks [#marks]

| Test | Passes if | Where |
|---|---|---|
| Recall and delay 5, **one run** | Solved (0.95) on 10 of 12 seeds, and in fewer steps than with today's rule | Laptop, plugged in |
| One small puzzle that needs making, one run | Making is added on every seed | Laptop, plugged in |
| No memory needed, one run | At most one copy kept, on 10 of 12 seeds | Laptop, plugged in |
| Many runs: puzzles, shapes, graphs | Within 0.02 of today's growth, no useless parts on shapes | GPU |
| Making on graphs | Added on 3 of 4 seeds within 900 steps (1 of 4 today) | GPU |
| Time | At most 25% more | GPU |

### What could go wrong [#risks]

| Risk | Answer |
|---|---|
| Errors of neighboring steps are alike, so luck looks like proof | Average the gain over blocks of steps before judging |
| A part pays only after it has learned for a while, as making does on graphs | A sharper comparison doesn't speed up learning. If it stays late: keep a failed trial's weights and shorten the wait |
| A part helps one step ahead and hurts later, as making does on video | Not solved here. Judge some gains on a short blind forecast, if it shows up in acting |
| Memory comes from the version that was used | The comparison sees one step only. Copies are kept up to date either way |
| With one run, learning itself may be too slow or noisy | Then growth isn't the limit. Check first with all parts on |

If the unit with all parts on can't learn from one run, the fallback is to let agents learn as a **group with shared weights**, and to say so.

## 3. Reward as a forecast [#reward]

Two things in the unit don't fit rewards yet.

| Obstacle | Proposal |
|---|---|
| The error, truth × log(forecast) − forecast, needs amounts of 0 or more; `trap`, `goal` and `casino` punish | Two colors, "good" and "bad", scaled by their running range; the value is the difference |
| Puzzle answers are cut down to the leading one | Values stay shares, never the leading answer |

A reward node hears the action and answers "how much good and bad follows?": the reward plus 0.9 × its best forecast for the next
frame, as in the [circuit agent](/studies/agent/act). First test: forecast rewards while a fixed policy acts, so that learning to
forecast and learning to act don't fail together.

## 4. Acting [#acting]

One world at a time, each for one ability; the next only after the last has passed.

| World | Tests | Circuit agent to beat |
|---|---|---|
| `walk` | Reward that comes later | 0.92 |
| `trap` | Punishment | 0.86 |
| `cue` | Memory, so growth | 0.83 |
| `swap` | Change without notice: forgetting, and a learning rate that has fallen | 0.89 |

The scores are from `results/agent/act.json`, all parts, last quarter of 10,000 steps; 1 is a perfect policy, about 0.9 the ceiling with random moves. Use the same
steps and number of agents, each with its own life.

**`swap` decides.** If the unit can't get close in these four, go back to separate models for scenes and puzzles instead of adding parts.

## Working light [#light]

| On the laptop | On the GPU machine |
|---|---|
| Code, docs, tests of a few seconds, `one_run.py` | Everything with "GPU" above |
| One process, one thread; single-run checks only when plugged in | Several seeds, suites, scenes |

## Not now [#later]

| Waiting | Until |
|---|---|
| Digits, spoken digits, citations in the unit | Step 4 |
| Dashboard of the unit | Step 2, when growth is settled |
| One learning rule for scenes and puzzles | `swap` shows what acting needs |
| Speed | It holds up a step |

---
title: Ideas
description: "Promising ideas that were dropped, buried, or never carried over to circuits, ranked, with the evidence and a quick test for each. Also what is closed, so it isn't tried again."
---

# Ideas worth reconsidering

From a sweep of every study, design log, and note, 2026-12-13. The pattern behind most entries: **a part
proved itself in pools of cells, then circuits replaced pools and the part was never carried over.**

## Test first [#first]

Ranked by strength of evidence and how directly each meets a current weak point. The expected gains are
guesses until tested.

| # | Idea | Level | Evidence so far | Weak point it meets | Quick test |
|---|---|---|---|---|---|
| 1 | **One winner per place** instead of per frame | Population | Pools: 0.85 against 0.50 for one pool, 10 of 10 seeds ([study](/studies/population/pools/local)). One winner per frame was hardly better than one pool ([study](/studies/agent/general#routing)) | Ball 0.83: one circuit has to learn every drift | Catch, 8,000 steps: fair competition per place among circuits |
| 2 | **Surprise-weighted updates** in circuits | Cell | The agent's most important part: −0.60 without ([ablation](/studies/agent/ablation)) | Ball 0.83 (0.67 before [sign of use](/studies/circuit/rules)): a small object is averaged away by the pixels around it | Catch: weight the output cell's update by its surprise. Not the hidden cells: there it diverged ([depth](/studies/circuit/depth#rule)) |
| 3 | **Recruit on surprise, hold what works** | Population | Both regimes kept, 0.82 against 0.36–0.39 ([study](/studies/population/pools/holding)); 3 pools for 3 actions ([study](/studies/population/pools/recruiting)) | Every circuit relearns after a change | **Done for circuits**: [kept skills](/studies/population/skills), and only circuits that are still wrong restart |
| 4 | **Learn only familiar frames** once warmed up | Population | Forage world model: 7.0–7.9 → 8.5–9.1, as good as the true model ([study](/archive/studies/forage-agent)) | The one-population world model is behind on forage (0.69 against 0.93) | Same agent, forage only |
| 5 | **Answers that start at zero** | Agent | Ties make the agent explore; random first values left it standing still at 0.0 ([study](/archive/studies/forage-agent)) | `recall` 0: agents idle. Their answer cells start at random | `recall` and `hidden`, first weights of the answer cells at 0 |
| 6 | **Slow resting weights** | Cell | Practice protects memory: recall 0.77, 0.86, 0.96 after 3, 10, 30 exposures ([v3 log](/archive/models/v3/design-log#consolidation)) | Nothing protects a circuit from forgetting | Changing puzzles, as in 3; compare the two |
| 7 | **Reward progress, not error** | Agent | Progress against a frozen copy only measures keeping up. Surprise beyond the usual works ([curiosity](/studies/agent/curiosity)) | `recall` 0 | **Done**: `recall` 0.65 after 30,000 steps |
| 8 | **Useful, not only right**: reliance decides who is kept | Population | For choosing, solved by the [council](/studies/population/council). Replacing by use instead of error: no gain | Copies pile up | Long lives, for copies only |
| 9 | **Attention as gain**: one learned loudness per input | Cell | `xgoal` 0.59 → 0.85 when its cues are read twice ([study](/studies/population/module#principles)) | `xgoal`, catch's ball | Both, against equal loudness |

Ideas 1 and 2 aim at the same weak point, and 3 and 6 at another: test each pair together.

## Direction: keep and reuse what works [#reuse]

Recorded 2026-12-13. Evolution keeps patterns that work and builds on them; it doesn't start from chance
each time. Today every population starts from fresh random circuits and forgets its winners when a run
ends. Instead, very successful cells and circuits could be classified, kept in a library, and drawn again in
later populations.

The brain is the model for this: groups specialized for memory, error prediction, or immediate response
share much the same building blocks, made different by genes and by local signals. Here the building block
is the [cell](/models/cell), the genes are the traits, and the local signals are the errors and inputs a
circuit happens to get.

| Question | Proposal |
|---|---|
| What is kept? | In order of how much it carries over: the traits; the wiring, signs, and delays; the learned weights too |
| How are patterns classified? | By what they are good at, measured on a fixed set of small tests: logic, memory, delay, prediction, fast response. Kinds should come out of the scores, not be named in advance |
| How are they reused? | New members are drawn partly from the library, with small variations, and partly at random |
| What decides which kind is drawn? | At first chance; later local signals, such as the kind of error a population is stuck on |
| When does a pattern earn its place? | When it helps on problems it was **not** selected on |

| Evidence so far | |
|---|---|
| For | Narrowing the trait bounds to what had worked raised single circuits from 32% to 75% of starts ([study](/studies/population/prune#bounds)). That was this idea done once, by hand |
| For | Problems want different kinds: learning rates near 0.45 for puzzles, 0.9 for catch's ball (same study) |
| For | Varied copies of the best rescue a badly drawn population: 0.32 → 0.49 ([study](/studies/agent/general#selection)) |
| For | Recruiting throws good circuits away. When "5 steps ago" returns after another puzzle, a population that recruits needs 4,296 steps to be 95% right again, 2,293 the first time: the circuit that solved it had been restarted in 14 of 15 runs. If all stay: 1,718 after 3,165 (medians of 20 seeds, 5,000 if never; [dashboard](/dashboards/population), *Changing puzzles*) |
| Against | Restarting the worst circuit as a variant of the best did not help on the grid ([study](/studies/population/prune#change)) |

**Tested 2026-12-13** ([study](/studies/population/library)):

| Use | Result |
|---|---|
| Copies of the best, for a problem that returns | No gain once scored by fresh tests: 0.77 passed early either way (online it looked like 0.90 against 0.75) |
| Winners as a start on new puzzles, drawn blindly | No gain; their learned weights hurt |
| Winners of a related puzzle | Works where the pattern is shared: long delays, 66% → 100% on "3 steps ago" |

| Recruits that start as the kept circuit that errs least at present | No: 0.76 passed against 0.80 for random ones ([study](/studies/population/skills#life)) |
| **Reading kept circuits as inputs** | **Works**: combined problems 71% passed against 36%, six levels deep ([study](/studies/population/skills)) |

So patterns are best reused whole, as building blocks, not as a starting point. **Next:** the same in the agent.

This fits the goal of no hand-made architecture: the patterns are found by selection, not designed.

## Direction: echo-state media [#media]

Recorded 2026-12-18 from the [grid study](/archive/studies/grid-log#memory). A shared memory that is only written
never formed structure (flat h, or a trail, or a haze). Media that carry structure by their own dynamics are
the alternative. Not yet tested.

| Work | Dynamic | Use for the grid |
|---|---|---|
| Echo-state networks, reservoirs ([edge of stability](https://arxiv.org/pdf/2308.02902)) | A fixed recurrent medium holds a fading echo; only a readout learns; best near the edge of instability | Measure a medium's information with a cheap readout first |
| [Wave physics as an RNN](https://arxiv.org/abs/1904.12831v2) (Hughes 2019) | A wave equation is a recurrent net; only the wave speed per place learns | A second-order medium with very few parameters |
| [Wave-RNN](https://arxiv.org/abs/2309.08045v2) (Keller et al. 2024) | Traveling waves in the hidden state encode the recent past; beat wave-free "bump" RNNs | Waves, not static bumps, carry history across a field |
| [Cortical traveling waves](https://pmc.ncbi.nlm.nih.gov/articles/PMC5933075) (Muller et al. 2018) | Waves carry temporal context across an area | One medium shared by local populations |
| Excitable media (FitzHugh–Nagumo type) | Fast excitation, slow recovery; a refractory tail makes waves one-way | +/− instability with built-in asymmetry |
| [Anticipative tracking](https://proceedings.neurips.cc/paper/2014/hash/2f2b265625d76a6704b08093c652fd79-Abstract.html) (Mi et al. 2014) | Slow adaptation makes activity lead a moving input | A forward lean from the same two-variable medium |
| [SORN](https://www.frontiersin.org/articles/10.3389/neuro.10.023.2009/full) (Lazar et al. 2009) | Spike-timing plasticity, a threshold held to a target rate, weight normalization: only all three together learned and stayed healthy | Resource limits and local learning in combination |
| Intrinsic plasticity ([Steil 2007](https://pub.uni-bielefeld.de/record/2142131), [ESN study](https://arxiv.org/pdf/2101.05848v1.pdf)) | A local gain rule toward a target output distribution; can also push into chaos | A homeostatic gain, with a stability check |
| [FORCE](https://pmc.ncbi.nlm.nih.gov/articles/PMC2756108) (Sussillo & Abbott 2009) | Readout fed back into a chaotic reservoir; fast learning tames the chaos | Feedback from populations into the medium |

Quick-test harness (seconds a run): a fixed medium over ~300 steps × 512 worlds; a local readout per pixel (3 × 3
patch of [frame, medium], shared weights) solved by least squares; near AUC, lean, and gain over the frame-only
and two-frame readouts. Media, simplest first:

| Medium | Parameters | Tests |
|---|---|---|
| Leaky trace in its own channel | Leak | Plain memory |
| Wave equation driven by the frame | Speed, damping | Propagating echo |
| Excitable: fast u, slow refractory v | Coupling, recovery | +/− instability, a directional tail |
| Resource depletion: activity uses a slowly recovering resource | Use, recovery | Competition for resources |
| Random 3 × 3 recurrent kernels | Gain across the edge of stability | Generic echo state |

Then populations that read and write the medium in competition, and local learning (homeostatic gain).

## Later [#second]

| Idea | Level | Evidence | When it would matter |
|---|---|---|---|
| Wishes as a drawn trait: some circuits learn from their readers instead of the broadcast | Circuit | Better than untrained layers in 29 of 30 runs, 0.54 → 0.85 in narrow ones ([depth](/studies/circuit/depth)) | `xgoal`, deeper features |
| Grow inside a circuit, then select among circuits | Circuit | Parity 4: 90% grown, 70% pruned; but 5 steps ago: 20% grown, 100% pruned ([growing](/studies/circuit/grow), [prune](/studies/population/prune#results)) | Never combined, and they fail on different things |
| A local patch plus a few random far pixels | Circuit | 0.63 → 0.68, where knowing the right place gives 0.71 ([study](/studies/population/pools/traits#echo)) | Replaces the hand-set 3 × 3 reach |
| Blend members with a layer of cells on top | Population | 0.79 against 0.75 for the winner ([study](/studies/population/pools/template)). Averaging and voting failed for acting ([study](/studies/agent/act#dropped)) | Predictions, not choices of action |
| Who answered, as an input to others | Population | The winner names the situation correctly 95–99.6% of the time ([study](/studies/population/pools/recruiting#compact)) | Hidden states: a ready-made memory for value and planning |
| Competition on top of shared hidden cells | Population | 0.70 where each alone fails; half the run time of separate stacks ([study](/studies/population/pools/competition)) | When 16–24 separate circuits get too expensive |
| Lessons from the agent's own imagined frame | Agent | Catch +0.08 ([ablation](/studies/agent/ablation)) | Errors that grow over imagined steps |
| Training noise of varied strength | Cell | Heavy noise 0.12 → 0.31, clean 0.86 → 0.79 ([benchmark](/studies/cell/benchmark#prediction)) | Noisy environments |
| Branches inside a cell, as a drawn trait | Cell | One cell: 0.50 → 0.93 ([study](/studies/cell/surprise#nonlinearity)); no gain once pools compete | Very small circuits |
| Cells with their own rhythm as a clock | Circuit | Enough timing to read out events 1–2 s back (R² 0.86, 0.62), little at 4 s (0.26) ([study](/archive/studies/competitive-v2#temporal)) | Delays beyond 6 steps |
| Different surprise thresholds per cell, so the count says how unsure a group is | Population | False alarms follow the threshold, 4% to 1% ([study](/studies/population/pools/traits)); as a confidence signal untested | Weighting one population's answer in another |
| Conditions for [own questions](/studies/population/questions#own) taken from what was just seen, instead of random | Population | Only conditions that pin down the whole input help | More than two or three inputs |
| Drop kept copies nobody reads | Population | Copies pile up, 50 in 60 problems ([study](/studies/population/skills#long)) | Long lives |
| Restart the worst as a varied copy of the best | Population | Rescues bad traits: 0.32 → 0.49 ([study](/studies/agent/general#selection)); no help for circuits on the grid | When the bounds are wide |

## From the first vision [#vision]

| Idea | Why it still fits |
|---|---|
| The same rule at every scale ([hypothesis](/archive/background/hypothesis)) | Selection by recent error already works for pools and circuits. Populations could be selected the same way inside an agent |
| Limited resources decide who learns | An update budget shared by a population would replace the hand-set pruning interval |
| Pending lessons, made permanent only if something important follows ([v1](/archive/models/v1/approach)) | Surprise or reward could decide which recent lessons are kept in idea 6's slow weights, without storing experience |
| A unified self ([cognition](/archive/background/integration-and-cognition)) | The agent's self is one channel today. It could be whatever its actions control best |

## Closed [#closed]

Tested and dropped; retry only with a new reason.

| Idea | Why |
|---|---|
| Weight decay toward zero; forgetting with time | Fights the target; erases memories during silence |
| Synaptic resources, hysteresis, imposed rhythm | No effect on learning; surprise does their job |
| Learning gated per cell and frame by its own surprise | Too few lessons: never learns. Weighting (idea 2) is different |
| Learning a frozen pool's leftover error | Loses both regimes |
| Layers trained to reconstruct their input | Below untrained layers in 28 of 30 runs |
| Hidden pools that feed back into the input pool | Ignored in every world |
| Plastic connections between rhythmic cells | Worse at every density |
| Competition over whole frames; soft routing by likelihood | One pool takes everything |
| Sum of errors as the signal for several answers | Cells can't tell whose error they hear; random signs solve it, as does the sign of each output's weight |
| Cells that gate other cells; traces instead of delays; updates weighted by surprise in hidden cells | Worse on puzzles ([study](/studies/circuit/rules#dropped)) |
| Errors followed through all cells and steps | No better than the sign of use |
| Recruits copied from the library, blindly or by present fit | No gain ([library](/studies/population/library), [skills](/studies/population/skills#life)) |
| Votes or taking turns when acting | Worse than the best circuit. A learned weighted sum works if the leader forecasts ([council](/studies/population/council)) |
| Circuits that learn from the population's error | Fail where state matters ([council](/studies/population/council#principles)) |
| Circuits that hear their leader or the council | They grow alike; no gain ([diversity](/studies/population/diversity#principles)) |
| Learning gated by surprise against one's own recent error; circuits judged against their peers; copies kept at surprises | Steady errors are never learned; constant churn; no gain ([tolerance](/studies/circuit/tolerance#principles)) |
| Growing only on surprise, or once per kept copy | Too few new circuits ([diversity](/studies/population/diversity#principles)) |
| Cells that read each other only at their own pixel | Catch's ball is lost |
| Bonus for surprise alone; for progress against a frozen copy | Addicted to luck; rewards keeping up, not progress ([curiosity](/studies/agent/curiosity#principles)) |
| Credit for the last few decisions | Tie at best |
| The action as an input; only the answer's weights per action | Worse; tie ([module](/studies/population/module#principles)) |
| Cells that read a random sample of the inputs | No gain, worse when few |
| Extra questions about the world, to help a value | Same gain from reading the cues twice. Planning is a different use, untested |
| Evolving whole agents across runs (`archive/scripts/evolve.py`) | Selection belongs inside one agent, while it lives |

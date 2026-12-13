---
title: Circuits and Populations
description: "Where the model stands: one cell, small random circuits of it, and populations of circuits that all learn from every step while the most accurate one answers. What is settled, what each strategy is worth, and what is still set by hand."
status: experimental
model: v3
---

# Circuits and populations

The current direction, as of 2026-12-13. Goal: no architecture fixed in advance; one cell and one
strategy for growing and selecting circuits, applied to any problem.

## How it fits together [#levels]

| Level | What it is | What it does |
|---|---|---|
| Cell | One weighted sum, a bias, a bounded output ([estimator](/models/candidates/estimator)) | Learns to reduce an error it hears |
| Circuit | 6 to 12 cells wired at random. They read the frame, each other, and the last step | Answers one question, e.g. "what will this pixel be?" |
| Population | Many circuits with different random traits, all asked the same question | All learn at once; the most accurate answers |
| Agent | Several populations, each with its own question | Predict, value, act |

## A step in a population [#step]

| Order | What happens |
|---|---|
| 1 | Every circuit reads the same frame and gives its answer |
| 2 | The circuit with the least recent error speaks for the population |
| 3 | The true answer arrives. **Every** circuit corrects itself, not only the one that spoke |
| 4 | Now and then the least accurate circuit is dropped, or restarts with new random traits |

Accuracy is tracked over about 500 steps, so one lucky answer doesn't win. For values the "true
answer" is itself an estimate (reward plus the population's own forecast), so low error is weaker
evidence there than for predictions.

## Learning inside a circuit [#learning]

| Rule | Detail |
|---|---|
| Output cells | Corrected by their own error |
| Other cells | Hear the same error, each with a fixed random sign; no signals are passed back through weights |
| Delays | Some cells correct what they did 1 to 6 steps ago, which is how memory forms |
| Memory | The last frame and the cells' last outputs |
| Random traits | Size, learning rate, first weights, tolerance, memory use, delay, weights per action: [bounds](/studies/prune#bounds) |

## Choosing a strategy [#strategies]

| Strategy | Use when | Evidence |
|---|---|---|
| Keep all | The default: fewest rules, best or tied | Acting: 0.80 |
| Prune to one or a few, slowly | Compute matters | Acting, to one: 0.78. [Puzzles](/studies/prune#results), to four: 96% |
| Prune, then restart the worst | Predictions in a world that changes | Puzzles that switch: [0.76 against 0.72](/studies/prune#change). Not confirmed for acting |
| Prune quickly | Never | Good circuits are dropped before they learn the hard part |
| One circuit | Simple problems only | Acting: 0.73; puzzles: 73% of starts |

## Signals [#signals]

Every signal is mapped to −1..+1: frames, outputs, rewards, and targets.

| Rule | Why |
|---|---|
| Automatic, from the running range | No hand-set units; rewards × 0.01 or × 100 give the same scores |
| One range per kind of signal | Scaling each input alone would blow up the noise of inputs that never change |

| Where | State |
|---|---|
| Acting in tiny worlds (`scripts/act.py`) | Automatic |
| Circuit module (`arlu/circuit.py`) | Expects −1..+1 from the caller |
| Agent (`arlu/agent.py`) | Independent of reward scale; frames must be 0 to 1 |

## What works, by question [#questions]

| Population's question | Status | Study |
|---|---|---|
| Logic, state, delay | 96% of starts | [Prune](/studies/prune) |
| Next frame on a grid | Catch: paddle 0.97, ball 0.67 four imagined steps ahead | [Prune](/studies/prune#results) |
| What follows each action | 13 of 14 tiny worlds | [Act](/studies/act) |
| The agent's whole world model | Ties on chase and avoid, behind on forage and catch | [Prune](/studies/prune#agent) |
| Two populations helping each other | No net gain yet | [Act](/studies/act#two) |

The default [agent](/models/candidates/agent) still uses the earlier pools, not circuits.

## Open [#open]

| Question | Why it matters |
|---|---|
| One module for predicting and acting | `arlu/circuit.py` and `scripts/act.py` implement the same circuit twice |
| Curiosity that fades for luck but not for hidden rules | `recall` fails because agents stop trying. Candidate: reward the watchers' progress, not their error |
| Combining a world model and values built from circuits | Planning gave the agent its best scores; acting here uses none |
| Scaling frames inside the agent | Needed for any environment whose pixels are not 0 to 1 |
| Still set by hand | Trait bounds, population size, pruning interval, discount, random moves, the grid's 3 × 3 reach |

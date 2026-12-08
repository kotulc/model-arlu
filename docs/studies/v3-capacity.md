---
title: "Proposal: v3 Learning Capacity"
description: "Proposal, not yet run. How many patterns one v3 cell can learn and still tell from new ones, across pattern size, overlap, exposure, delay, and cell type."
date: 2026-12-07
model: v3
tags: [single-unit, proposal, memory, capacity]
---

# Proposal: learning capacity of one v3 cell

**Status: proposal for review; nothing has been run.** A single cell has one output, so it
cannot say *which* pattern it saw. What it can do is respond less to familiar patterns than
to new ones. This study measures how many patterns it can learn before that difference
fades, and what sets the limit.

## Questions [#questions]

| # | Question |
|---|---|
| 1 | Capacity: how many patterns `K` can a cell learn and still tell from new ones? |
| 2 | Interference: does learning set B erase set A (retroactive), or does A slow learning of B (proactive)? |
| 3 | What sets the limit: pattern size, overlap, number of exposures, spacing? |
| 4 | Time span: what lasts after a delay, once short-term depression (`uᵢ`, `R`) has recovered? |
| 5 | Cell type: do responders, pacemakers, and random cells differ? |

## Measure [#measure]

| Item | Definition |
|---|---|
| Response | Share of a 2 s probe spent firing, plus latency to the first firing |
| Familiarity | Per pattern: response to a new pattern minus response to the learned one |
| Discrimination | ROC AUC of responses: learned vs matched new patterns (0.5 = chance, 1 = perfect) |
| Capacity | Largest `K` with AUC ≥ 0.75 (threshold open for review) |
| Probe mode | Frozen: every probe starts from a copy of the post-training state, so probes do not teach. Live: probes in sequence with plasticity on, as in normal use |

## Design [#design]

| Factor | Levels |
|---|---|
| Patterns `K` | 1, 2, 5, 10, 20, 50, 100 random binary patterns |
| Size (share of 100 pixels lit) | 5%, 10%, 20%, 50% |
| Overlap | Independent random patterns; prototype + noise families (10–50% of pixels flipped) |
| Exposures per pattern | 1, 3, 10 (2 s each, 8 s gaps, interleaved in random order) |
| Spacing | Massed (all repeats in a row) vs interleaved |
| Delay before test | 0, 60 s, 10 min, 1 h of silence |
| Interference | Learn A (`K` patterns), learn B, test A; and the reverse order |
| Cells | Default cell; 60 random cells (rates ×/÷2, `b` in [1/6, 1.2]), split into responders and pacemakers |
| Repeats | 5 seeds per condition (pattern draws and order) |

Each run starts with weights at `w₀ = 0.5` (uniform), so new patterns start at the same
drive; a random-start condition (`w₀ = 0`, spread 1) is repeated for the main curve.

## Controls [#controls]

| Control | Separates |
|---|---|
| No learning (`τ` very large) | Long-term (weights) from short-term (depression) familiarity |
| Test at 0 s vs 1 h | Short-term from long-term familiarity |
| Shuffled labels | Chance level of the AUC |
| Matched new patterns | Same size and overlap statistics as the learned ones |

## Expected outcomes [#expected]

| Prediction | Reason |
|---|---|
| Long-term familiarity persists without decay | Weights do not decay; only interference can erase them |
| Capacity falls with pattern size and overlap | Each pattern lowers the weights it shares with others, so new patterns drawn from used pixels look familiar too |
| Sparse patterns store more | Fewer shared synapses, as in sparse associative memories |
| Spaced exposure beats massed | Depression gates learning (`aᵢ = xᵢuᵢ`), so repeats in a row learn less |
| Strong pacemakers store little | Their own firing meets the target, so repeated input learns little weight |

## Execution [#execution]

| Item | Plan |
|---|---|
| Code | `scripts/capacity.py` on the Python model (any input size), results in `results/v3-capacity/` |
| Runtime | About 1 min for the largest single run; the full grid in parallel, under an hour |
| Order | 1. Capacity curve (K × size, default cell, 3 exposures, frozen probes). 2. Delay and live probes. 3. Overlap and interference. 4. Random cells |
| Report | This page becomes the study: setup, curves, findings, open questions |

## For review [#review]

| Decision | Options |
|---|---|
| Familiarity as the measure | Familiar vs new only (proposed), or also selectivity: a cell trained to respond more to some patterns |
| Capacity threshold | AUC ≥ 0.75 (proposed) or a d′ criterion |
| Input size | Fixed at 100 synapses (proposed), or also 400 and 900 to see how capacity scales with synapse count |
| Probe mode | Frozen probes as the main measure (proposed) or live probes |
| Scope | Single cells only; population capacity waits for Phase 2 |

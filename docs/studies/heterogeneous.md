---
title: Heterogeneous Populations - Random Connectivity and Per-Cell Parameters
description: "Per-cell random index sets (in one pool and in a hidden pool) and per-cell η, ρ, θ sampled from ranges. On local worlds random reads only lose accuracy; on the long-range echo world a local patch plus 10 random reads recovers most of the reach gain (0.63 → 0.68, oracle 0.71). Sampled parameters are neutral; θ sets each cell's false-alarm rate (4% → 1%), η below about 0.5 slows learning, ρ has no effect."
date: 2026-12-11
model: v3
tags: [population, connectivity, parameters]
---

# Heterogeneous populations: random connectivity and per-cell parameters

Until now every pool used one shared filter on fixed radius-2 patches and global parameters.
Here each cell gets its own index set and, optionally, its own η, ρ, θ. Script:
`scripts/hetero.py`; results: `results/estimator/hetero.json` (3 seeds).

## Summary [#summary]

| Question | Answer |
|---|---|
| Random connectivity in one pool? | Accuracy falls with the chance of reading the neighbourhood: random 5 of 32 → 0.16–0.27; random 16 → 0.61–0.71; all 32 → 0.88–0.92 (= local) |
| Distance-biased (near)? | 0.59–0.65; better than uniform random, worse than the patch |
| Per-cell parameters? | No gain or loss in accuracy or novelty detection at the pool level |
| η range | Below about 0.5 learns slower (action: 0.83 vs 0.92 in 20k frames); 1–4 equal |
| ρ range | No effect over 0.01–0.25 |
| θ range | Sets each cell's false alarms (1.8 → 4%, 2.3 → 2%, 2.7 → 1%); no effect on accuracy |

- These worlds are local, so a single pool gains nothing from long-range or random reads.
  Random connectivity can only pay off when other pools relay what a cell does not read.
- Heterogeneous θ gives a population with graded sensitivity: how many cells fire becomes a
  graded measure of surprise.

## Method [#method]

| Item | Value |
|---|---|
| Pool | Layer defaults, per-cell weights (local shared as the convolutional reference) |
| Reads | Shift: this and the last frame at each index; action: this frame at each index plus the action one-hot |
| Connectivity | local (radius-2 patch); near (5 pixels, probability exp(−d²/2s²), s 4); random m (m of 32, uniform); full |
| Ranges | η log-uniform [0.25, 4]; ρ log-uniform [0.01, 0.25]; θ uniform [1.5, 3] |
| Isolating ranges | One run sweeps a range: cells see statistically the same input, so cells are binned by their sampled value (terciles, pooled over seeds) |
| Noise floor | θ cannot change accuracy, so R² spread across θ bins (±0.04 on random 10, 0 on local) bounds bin noise |

## Results [#results]

Test R² at σ 0.1, false alarms, and novel-speed AUC; fixed parameters.

| Layout | Shift R² | Shift AUC | Action R² | Action AUC |
|---|---|---|---|---|
| local shared | 0.87–0.89 | 0.99–1.00 | 0.91–0.95 | 0.82–0.84 |
| local | 0.87–0.88 | 0.99–1.00 | 0.91–0.92 | 0.82–0.85 |
| near | 0.61–0.65 | 0.97–0.98 | 0.59–0.63 | 0.76 |
| random 5 | 0.20–0.27 | 0.79–0.88 | 0.16–0.21 | 0.54–0.59 |
| random 10 | 0.50–0.52 | 0.95–0.96 | 0.44–0.50 | 0.70–0.73 |
| random 16 | 0.66–0.71 | 0.98–0.99 | 0.61–0.69 | 0.76–0.80 |
| full | 0.88–0.89 | 0.99–1.00 | 0.91–0.92 | 0.83–0.86 |

Per-cell parameters, all three sampled together vs fixed: local shift 0.86–0.87 (0.87–0.88);
local action 0.87–0.89 (0.91–0.92, the slow low-η cells); random 10 unchanged.

Terciles, local layout (bin median: R², false alarms):

| Parameter | Low | Middle | High |
|---|---|---|---|
| η, action | 0.40: 0.83, 2.6% | 1.07: 0.92, 1.5% | 2.44: 0.92, 1.5% |
| ρ, action | 0.02: 0.90, 1.6% | 0.05: 0.91, 1.5% | 0.14: 0.91, 1.7% |
| θ, shift | 1.76: 0.87, 4.1% | 2.27: 0.87, 1.8% | 2.73: 0.87, 1.1% |
| θ, action | 1.76: 0.90, 3.1% | 2.27: 0.91, 0.9% | 2.73: 0.91, 0.3% |

## Random reads in a hidden pool [#hidden]

Input pool: local, reads this frame and its own last estimate, targets the next frame (alone:
R² 0.62–0.66). Hidden pool: per-cell weights, reads the input pool's estimate and surprise
through its own index set, targets the next frame. Script: `scripts/hidden_reads.py`; results:
`results/estimator/hidden-reads.json`.

| Hidden reads | As decoder (output) | As feedback to the input pool |
|---|---|---|
| local | 0.68–0.70 | 0.64–0.68 |
| near | 0.54–0.59 | 0.62–0.67 |
| random 5 | 0.18–0.25 | 0.64–0.68 |
| random 10 | 0.44–0.47 | 0.61–0.66 |
| random 16 | 0.56–0.60 | 0.61–0.67 |
| full | 0.69–0.71 | 0.63–0.67 |

- Decoder: the same pattern as one pool; accuracy tracks whether a cell reads its neighbourhood.
- Feedback: no gain and no harm for any layout; the input pool learns to ignore what does not help.
- Relay alone does not reward random reads on a local world; that needs long-range structure.

## Long-range world (echo) [#echo]

[World](/studies/world-benchmark) `echo`: a driver bump moves ±1 and flips direction with
probability 0.2; an echo bump half a ring away follows it one frame late. Near the echo the
next frame is readable 16 pixels away and unpredictable locally when the driver flips. Cells
read this and the last frame at their indices. Commands: `python scripts/hetero.py echo`,
`python scripts/hidden_reads.py echo`.

| Reads | One pool | Hidden decoder | Hidden feedback |
|---|---|---|---|
| local | 0.62–0.64 | 0.59–0.62 | 0.57–0.58 |
| local+antipode (oracle) | 0.70–0.71 | 0.63–0.68 | 0.57–0.58 |
| local+random 5 | 0.64–0.66 | 0.58–0.64 | 0.57–0.58 |
| local+random 10 | **0.67–0.69** | 0.63–0.68 | 0.57–0.58 |
| near | 0.49–0.52 | 0.50–0.52 | 0.56–0.58 |
| random 10 | 0.54–0.57 | 0.54–0.58 | 0.55–0.59 |
| random 16 | 0.63–0.65 | 0.61–0.63 | 0.57–0.59 |
| full | 0.71–0.73 | 0.68–0.71 | 0.57–0.58 |

Hidden roles: the input pool (local, own last estimate) alone scores 0.55–0.58.

- Reach pays off here: a local patch plus 10 random pixels recovers most of the gain of the
  antipode oracle (0.63 → 0.68 vs 0.71), with no knowledge of where the structure is.
- Random reads alone still lose the local signal; keep the patch and add sparse random reach.
- Relay through a hidden decoder gives the same pattern; as feedback, nothing helps yet.

## Next [#next]

| Idea | Why |
|---|---|
| Why feedback never helps | The input pool ignores hidden estimates on every world so far |
| Graded population surprise from heterogeneous θ | Count of firing cells as confidence |

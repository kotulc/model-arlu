---
title: Pool Configurations - Feedback, Hidden Pools, and Decoders
description: "First wiring study with arlu/network.py on the shift world. A decoder pool improves a recurrent input pool (R² 0.61–0.66 → 0.68–0.69); a hidden pool predicting its inputs ahead adds nothing yet; nothing beats reading the raw previous frame (0.87–0.89). The bottleneck is history: estimates of the next frame are a poor memory, and pools learn only their own targets (no credit flows from the decoder)."
date: 2026-12-11
model: v3
tags: [population, recurrence, architecture]
---

# Pool configurations: feedback, hidden pools, and decoders

> **Archived.** The current model is described under [Models](/models).

First study of pool topologies ([exploration area](/archive/models/candidates#exploration)), wired with
`arlu/network.py`. Script: `scripts/configs.py`; results: `results/estimator/configs.json`.

## Summary [#summary]

| Question | Answer |
|---|---|
| Does a decoder pool help? | Yes on a recurrent input pool (0.61–0.66 → 0.68–0.69); no on a feedforward one (already 0.88–0.89) |
| Hidden pool predicting its inputs ahead? | No gain over the input pool alone (0.61–0.68) |
| Encoder-decoder? | Matches the decoder alone (0.61–0.70) |
| Encoder estimating *now*, hidden pool carrying the dynamics? | Fails (0.19–0.52): the hidden pool sees one frame and can't infer direction |
| Settling (3 steps per frame)? | No effect once last-frame signals are kept apart from settling |
| Best | Reading the raw previous frame: 0.87–0.89 |

Two limits explain most of it:

- **History.** Pools remember through estimates of the next frame, which lose direction of
  motion; the raw previous frame keeps it.
- **Local targets.** Each pool learns only its own target; unlike a trained encoder-decoder, no
  signal from the decoder shapes the encoder's code.

## Setup [#setup]

| Item | Value |
|---|---|
| World | [Shift task](/studies/cell/world-benchmark), 32 pixels; train σ 0.1, 20k frames; test 2k frames, learning off |
| Pools | Layer defaults (K 4, signed, shared, bounded [0, 1]); radius-2 patches of every signal read |
| Signals | `obs`, `next`; per pool `z` (estimate), `a` (surprise); `-1`: value at the end of the last frame |
| Ahead | The pool learns from last frame's reads toward its target now, then estimates from this frame's |

| Config | Pools (reads → target) | Output |
|---|---|---|
| two frames | in: obs, obs-1 → next | in |
| memory | in: obs, in.z-1 → next | in |
| memory feedback | in: obs, in.z-1, hid.z → next; hid: in.z, in.a → next | in |
| hidden ahead | as memory feedback; hid → in.z, ahead | in |
| decoder | memory; dec: in.z, in.a → next | dec |
| encoder-decoder | hidden ahead; dec: in.z, hid.z → next | dec |
| encoder-decoder now | in: obs, hid.z → obs; hid: in.z, in.a → in.z, ahead; dec: in.z, hid.z → next | dec |
| two frames decoder | two frames; dec: in.z, in.a → next | dec |

## Results [#results]

Test R² of the output pool's estimate of the next frame, range over 3 seeds; 1 settling step
(3 steps within 0.05 except where noted).

| Config | σ 0 | σ 0.1 |
|---|---|---|
| two frames | 0.92–0.93 | 0.87–0.89 |
| two frames decoder | 0.91–0.93 | 0.88–0.89 |
| memory | 0.71–0.74 | 0.61–0.66 |
| memory feedback | 0.72–0.75 | 0.64–0.67 (3 steps: 0.63–0.72) |
| hidden ahead | 0.71–0.74 | 0.62–0.66 |
| decoder | 0.75–0.80 | 0.68–0.69 |
| encoder-decoder | 0.76–0.80 | 0.63–0.70 |
| encoder-decoder now | 0.30–0.54 | 0.21–0.52 |

## Next [#next]

| Idea | Why |
|---|---|
| Hidden pools with their own memory (own last estimate, or a slow trace of their inputs) | Lets a pool carry velocity without reading raw past frames |
| Decoder error or surprise sent back as the encoder's learning gate or target | Local credit assignment in place of backprop |
| Random masks and per-cell parameters | Heterogeneous populations, not one shared filter |
| Action world, longer horizons | Shift at one frame ahead favours the raw previous frame |

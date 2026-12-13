---
title: Agent Ablation - Which Parts Are Needed
description: "Removing the agent's parts one at a time, then together on new seeds: single-branch cells without power memory, contest memory, or curiosity score the same as the full agent (change -0.002 ± 0.008). Surprise pooling matters most by far (-0.60), then shared pools, planning, the sense of self, and the output bound. The simplified agent needs its shared pools: with default traits, chase drops from 0.90 to 0.80."
date: 2026-12-12
model: v3
tags: [agent, ablation]
---

# Agent ablation: which parts are needed

Starts from the full agent of the [catch study](/studies/catch) (four shared pools, imagination, a
bias per branch). Script: `scripts/ablate.py`; 10,000 steps, last quarter scored without
exploration (0 random, 1 hand-written policy). Changes are paired by seed.

## Summary [#summary]

| Question | Answer |
|---|---|
| What can go? | Branches (with their signs, leak, and bias), input-power memory, contest memory, curiosity: together −0.002 ± 0.008 on 10 new seeds |
| What matters most? | Surprise pooling: without it every environment fails (−0.60) |
| Is the simplified agent as good everywhere? | With shared pools and imagination, yes. With default traits, chase drops 0.90 → 0.80 |

## One part removed [#single]

Change of the mean over four environments. Screen: 5 seeds. Confirmation: 10 other seeds.

| Part | Screen | Confirmation | Largest effect | Decision |
|---|---|---|---|---|
| Surprise pooling (→ mean) | −0.60 | — | Chase −0.96 | Keep |
| Shared pools | −0.09 | — | Catch −0.27 | Keep |
| Planning (depth 4 → 1) | −0.09 | — | Chase −0.18 | Keep |
| Self | −0.08 | — | Forage −0.20 | Keep |
| Output bound | −0.07 | — | Chase −0.11 | Keep |
| Margin of the bound | −0.05 | — | Catch −0.14 | Keep |
| Imagination | −0.04 | — | Catch −0.08 | Keep |
| Soma bias | −0.01 | −0.04 | Catch −0.08 | Keep |
| Exploration | +0.02 | −0.04 | Forage −0.13 | Keep |
| Error spread | −0.01 | −0.03 | Forage −0.05 | Keep |
| Familiarity | −0.02 | −0.02 | Forage −0.06 | Keep |
| Fair contest | +0.02 | 0.00 | None | Keep: essential in [local specialization](/studies/local-pools) |
| Branches (4 → 1) | −0.01 | −0.02 (with branch bias) | Catch −0.03 | **Remove** |
| Branch bias | +0.01 | (above) | None | **Remove** |
| Power memory | 0.00 | 0.00 | None | **Remove** |
| Contest memory | 0.00 | 0.00 | None | **Remove** |
| Curiosity | 0.00 | +0.01 | None | **Remove** |

Removing curiosity *and* exploration cost forage 0.26 in the screen: each covers for the other.

## Parts removed together [#together]

Cumulative, 10 new seeds.

| Removed | Change |
|---|---|
| Branches, branch bias | −0.019 ± 0.011 |
| + power memory, contest memory | −0.015 ± 0.005 |
| **+ curiosity** (adopted) | **−0.002 ± 0.008** |
| + fair contest | −0.026 ± 0.025 |
| + error spread | −0.012 ± 0.007 |
| + familiarity | −0.026 ± 0.007 |

## Simplified agent [#simplified]

16,000 steps, 5 seeds, as in the catch study.

| Agent | Forage | Catch | Chase | Avoid | Mean |
|---|---|---|---|---|---|
| Full, before | 0.86 | 0.74 | 0.95 | 0.98 | 0.88 |
| Full, simplified | 0.90 | 0.70 | 0.94 | 0.97 | 0.88 |
| Default traits, before | 0.95 | 0.47 | 0.90 | 0.98 | 0.82 |
| Default traits, simplified | 0.93 | 0.48 | **0.80** | 0.96 | 0.79 |

Single-branch cells rely on the shared pools; without them branches still help on chase.

Shared pools and imagination became the defaults after this study.

## Limits [#limits]

- Small environments; a part useless here may matter elsewhere.
- Parts marked "keep" on weak evidence: fair contest, familiarity, error spread.

## Reproduce [#reproduce]

| Results | File (`results/agent/`) |
|---|---|
| Screen, confirmation | `ablate-screen.json`, `ablate-confirm.json` (from before the removal; `ablate.py` now covers the remaining parts) |
| Simplified agent | `simple-<env>.json`, from `scripts/limits.py` |

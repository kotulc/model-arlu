---
title: Design Log
description: "The design conversations that produced model v2, condensed: the first draft, its review, and the homeostatic revision."
date: 2026-12-04
model: v2
---

# Design log: from v1 to v2

> **Archived.** The current model is described under [Models](/models).

User turns are reproduced as written; assistant turns are condensed to their decisions and
equations. The source transcript and draft model are kept in
`notes/2026-12-04-v2-update/`. Use the [model v2 specification](/archive/models/v2) for
implementation.

## 1. Absolute threshold and dynamic bias [#threshold]

**User:** Related to the previous conversation about the dynamic learning updates and
revised model I have some questions and tweaks: I want to better understand the activation
threshold and when testing we found issues with setting the threshold from some derived
fraction of weight values due to limited stimulus, my fix is simply setting this value to
1.0 such that at least two synapses would need to receive input to trigger activation. Also
I would adjust the model by dynamically setting trace bias based on resource utilization;
the idea would be that over utilization of resources would make the bias increasingly
negative and vice versa

**Assistant:**
- Replace `θ = sN` with an absolute, configurable threshold, default 1, with a strict
  inequality, `y = 1[R Σwx > 1]`, so a single maximal synapse never fires. The threshold
  becomes independent of N, harder to reach under depletion, and depends on learned
  associations rather than relative weights.
- Resource-dependent bias: `b(R) = 2R − 1` in the existing preference, from association-only
  at `R = 1` to suppression-preferring at `R = 0`. This creates a loop: plentiful resources →
  association → more firing → depletion → suppression → less firing → recovery.
- Caveat: plasticity is already scaled by `R`, so deep depletion stalls suppression too.

## 2. Complementary rates instead of bias [#rates]

**User:** Ah yes I forgot plasticity is reduced as resources become more scarce, previously
we did have a dynamic where suppression increased as resource availability approached zero
and association increased as they approached 1.0, that sounds like a better dynamic

**Assistant:**
- Let resources set the balance instead of scaling all plasticity: `η₊ = ηR`, `η₋ = η(1 − R)`,
  summing to `η`.
- Use this instead of the dynamic bias, keeping phase and resource regulation separate.
- Open question: if suppression stays possible at `R = 0` and still costs resources, the
  resource bounds no longer hold.

## 3. Resource-neutral suppression [#neutral]

**User:** Good point, I would maybe opt to make suppression resource neutral. What are the
implications of that? Does it still make sense for association to draw resources? What is
the evidence for and against?

**Assistant:**
- Resource-neutral suppression is a reasonable abstraction if `R` means capacity for growth;
  the evidence supports the asymmetry qualitatively, not literally free suppression (sources
  in [Approach](/archive/models/v2/approach)).
- Proposed `q = (η/D)(R[z]₊ − (1 − R)[−z]₊)` and `Ṙ = ρ(1 − R) − cₐRy − c_w Σ[q]₊`; no new
  parameters or states.
- Implications: self-regulation, forgetting under depletion, competition, indirect recovery,
  possible oscillation, and negative tags that may persist when resources recover.

## 4. Documentation request [#docs]

**User:** great, distill this update and how we got here into .md docs: dev-log.md
(transcript) and updated_model.md

The draft flagged two open points: tag formation still scales with `R`, so a depleted
neuron forms no new negative evidence; and negative tags may persist during recovery.

## 5. Review before implementation [#review]

The draft was checked by hand and with a throwaway simulation before coding.

| Item | Finding |
|---|---|
| Bounds, budget, exponential targets, zero-crossing time | Correct |
| Two-input property | Holds with strict `>` |
| Weakening at `η(1 − R)/D` | At `R ≈ 1`, `k₋ ≈ 0`: negative tags never consolidate and stay in `D`, slowing all later learning. One pixel at the negative phase kept `w = 0.5` with its tag stuck at −0.99 (v1: `w → 0.007`) |
| `θ = 1` with 100 inputs | Nearly any multi-pixel pattern fires; continuous input fires 100% of the time |
| Regulation loop | Needs negative-phase input; phase-aligned stimuli form no negative tags |

Weakening rules compared over 300 s at defaults:

| Case | `η(1 − R)/D` | `η/D` | `η(1 − R/2)/D` |
|---|---|---|---|
| 1 pixel at the negative phase: `w` / leftover `z` | 0.50 / −0.99 | 0.01 / −0.07 | 0.01 / −0.14 |
| Group A positive then negative: `w` | 0.24 | 0.02 | 0.04 |
| Flash train and continuous input | Same | Same | Same |

Decisions:

| Decision | Choice |
|---|---|
| Weakening rate | `k₋ = η/D`: always available and resource-neutral; growth's share still falls with `R` (`k₊/k₋ = R`) |
| Threshold | Keep `θ = 1`, configurable per experiment |
| Tag step across zero | Freeze the start-of-step sign, matching the other frozen coefficients; check convergence against RK45 |
| Tag formation | Keep `ηRx(p − z)`; R-independent formation is a separate, later test |
| Threshold-only comparison | Run v1 at `s = 0.01` (`θ = 1` for N = 100) before replacing the code, rather than adding mode switches |

## 6. Revision: minimal parameters, homeostatic learning [#revision]

The first v2 draft above was implemented and studied, then reworked before being committed.
Decisions from the follow-up discussion (2026-12-05):

| Topic | Decision |
|---|---|
| Design goal | Fewest parameters and assumptions; intrinsic parameters drawn at random per cell, all else derived or regulated |
| Consolidation cost | Removed: consolidation is a background process, not a resource drain |
| Weights | Signed, `[−1, 1]`: the net of excitatory and inhibitory synapse populations |
| Learning goal | Temporal equilibrium: fire neither too much nor too little for the input received |
| Role of `R` | Short-term activity; its distance from 0.5 sets the bias (sign) and, per window, the update size |
| Tags | Input × biased rhythm, summed over a window, only while a stimulus is present |
| Competition | Tags share the window's budget in proportion to their size |
| New parameters accepted | Window `W`; connectivity density (as an initial-state setting) |

## 7. Sketches that shaped the rules [#sketches]

Each variant ran 1200 s of 10×10 protocols in throwaway code before implementation.

| Variant | Result | Change made |
|---|---|---|
| Error from firing per synapse (delta rule) | Misread the intent: the error should come from `R`, not `y` | Error moved to window-average `R` |
| Error sign gates which tags consolidate; static `b` | Steady over-activity never corrected (rhythm averages to zero tags); anti-phase inputs never moved | Sign from tags only; `b` derived from `R` |
| `b = 2R − 1` | Over-active 5 s flashes still grew weights; starved cells pruned anti-phase input to 0.04 | Log-odds bias |
| Log-odds clipped at ±1 | Correct directions; `p` touches 0 at the trough when one-sided | Unclipped: `\|p\| > 0` beyond `R = 0.73` / `0.27` |
| Averaged vs. summed tags | Identical once competition normalizes: each window spends its whole budget, so `W` sets the rate | Summed; `W` is the plasticity parameter |
| Error over the whole window | Sparse input could never reach the target | `R̄` and tags over stimulus time only |

## 8. Open: the threshold margin [#margin]

Proposed for a later variant: credit each synapse with its signed contribution to the
overshoot or undershoot of the threshold at each step, so big overshoots prioritize
suppression of the contributing inputs and big undershoots association. A short-term signal
alongside the window error. To push drive down it must follow the signed contribution
(`Δwᵢ ∝ −margin · xᵢ`), not shrink weight magnitudes, which would weaken inhibition too.

## 9. Iteration: drain, credit, speed, decay [#iteration]

Follow-up on the base v2 after dashboard review (2026-12-05). Each change was sketched in
throwaway code first, then adopted.

| Question | Variants tried | Decision |
|---|---|---|
| Sustained input never empties `R` | Drain `∝ R` floors at `ρ/(ρ + cₐ)` = 0.2 | Fixed drain `cₐy`: `R` falls to `1/Σwx` (0.02 whole field), where firing stops |
| Faster learning | Shares by `max\|z\|`: whole-field input oscillates (E ±0.28) | Rejected; keep `1 + Σ\|z\|` |
| Per-synapse resource `uᵢ` (drain `xᵢy`) | As gain only: input-specific fatigue, compounding `R·u`. As local bias: noise grew while over-active (E −0.26); anti-phase input grew | Rejected: local fatigue carries no cell-wide direction |
| Credit assignment | Use credit `Σxᵢy` / `Σxᵢ(1−y)` signed by `E`: modest gain. Threshold margin: prunes under-active cells, crowds out tags | Use credit adopted, then simplified (next row) |
| Simpler credit | Tag term `xᵢ(y* − y)`, `y* = ρ/(2cₐ)` derived | Adopted: matches use credit; no extra state or sign rule |
| Remove the bias | Rhythm-only tags: phase-aligned stuck at E −0.31 | Keep the log-odds bias |
| Short-term suppression | `R²` in the drive: gentler pruning, slower learning | Not adopted |
| Speed | `W` 2 / 5 s; `E` integrated across windows (2–10× faster, overshoots) | `W = 5` |
| Unused inputs | Decay of all weights vs. only unused ones, during stimulus only | `ẇᵢ = −λwᵢ\|wᵢ\|` for unused inputs, `λ = 0.002` |
| Brief flashes reaching target | `cₐ` 0.03–0.2 | None reaches `R̄ = 0.5`; `cₐ = 0.1` keeps them near it, so the rhythm still differentiates |
| Stimulus-only accounting | Audit of every sum and mean | Window firing fraction and experiment summaries now use stimulus time only |

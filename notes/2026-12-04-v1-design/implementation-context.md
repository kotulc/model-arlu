# Coding-agent handoff

Implement a minimal, deterministic single-neuron simulator using `model-dynamics.md` as the normative specification and `approach.md` for rationale. Keep the neuron model independent from solver, experiment runner and visualization. No additional biological parameters without explicit justification.

## Requirements

- Eight intrinsic parameters: eta, rho, c_a, c_w, f, phi, b, s. Store w[N], z[N], R; all normalized. Use vectorized operations where appropriate, float64 initially. No mandated programming language or framework; use the existing project stack.
- Expose pure functions for temporal preference, activation, competitive allocation, continuous RHS, and bounded exponential step. Validate shape, finite values and domains; all substep derivatives read the old snapshot.
- Use signed tags as pending evidence. Phase controls sign and magnitude; tags move toward preference under input and are consumed by consolidation even when weights cannot change. No independent decay, tag saturation threshold, suppression state or consolidation rate.
- Charge resource cost for total absolute allocated capacity, not realized weight change. Use R-proportional activation drain in the reference (explicit modeling convention).
- Implement discrete integration and a reference integration path. Support windowed weight commits using shadow weights as the baseline proposal; one-step windows must match ordinary discrete mode. Preserve the temporal order of positive/negative updates. Do not average unweighted inputs or reset tags at a window boundary.
- Keep timestep/window size, initialization, duration, input schedules and random seeds external to intrinsic parameters. Log committed weights, tags, resources, activation, preference and allocation; distinguish shadow state if exposed.
- Use stable exponential coefficient `-expm1(-rate*h)`, handle zero rate explicitly. Derive the resource target using the proportional drain coefficient, not frozen absolute expenditure. Validate numerical invariants; do not hide errors with clipping.

## Deliverables / acceptance

1. State/config definitions, validated reference RHS and exponential step.
2. Simulation interfaces for discrete, reference and windowed execution; deterministic input schedules.
3. Unit tests for analytic frozen updates, bounds, zero-rate handling, saturation consumption, competition, phase signs, activation threshold and resource accounting.
4. Experiments for quiescence, sustained input and rest, phase-aligned pulses, competing inputs, contradictory learning, timestep refinement and window-size comparison. Record runtime and error, not just plots.
5. Short README explaining parameters, execution options and how to run tests/experiments. Document assumptions and any deviations.

## Explicit non-goals

No network entrainment, adaptive frequency/phase, dendritic compartments, separate protein pools, automatic sparsity control, passive forgetting or arbitrary additional learning constants. Population experiments come later: configured heterogeneity first, bounded random initialization second.

## Open issues to report rather than silently fix

Hard threshold may chatter in continuous time; define sampling/event conventions and compare refinement. Windowed commits alter feedback and may not actually accelerate execution. Input-only tagging has no explicit postsynaptic coincidence gate. Threshold fraction is not measured sparsity. Rate ranges, initialization defaults, reference solver, and information-gain metric have not been fixed. The shadow-weight algorithm and exact frozen-coefficient formulas are implementation clarifications developed in this export, not pre-existing empirical findings.

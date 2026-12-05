# Model dynamics — reference specification

## State and configuration

For N >= 1 synapses, store weights w[N] in [0,1], signed tags z[N] in [-1,1], and shared resource R in [0,1] (2N+1 dynamic state values). Time is external simulation state. Inputs x[N](t) in [0,1] are exogenous; y is derived binary activation. All parameters are finite.

| Parameter | Domain | Meaning |
|---|---|---|
| eta | >= 0 | Shared plasticity rate, inverse time |
| rho | > 0 | Resource recovery rate, inverse time |
| c_a | >= 0 | Activation drain rate, inverse time |
| c_w | >= 0 | Resource cost per allocated tag unit |
| f | > 0 | Oscillation frequency, cycles/time |
| phi | [0, 2pi) | Phase offset, radians |
| b | [-1,1] | Oscillatory bias |
| s | (0,1] | Threshold fraction |

No universal finite upper bounds for rates were agreed; enforce finite values and configure bounded experimental ranges. Initial weights, tags, resources, input schedule, timestep and window length are configuration/execution choices, not additional intrinsic regulatory parameters. Suggested test defaults: z=0, R=1, explicit configurable w; no universal numeric rate defaults were agreed.

## Continuous reference

Use `[a]_+ = max(a,0)`.

```math
p(t)=\frac{\sin(2\pi ft+\phi)+b}{1+|b|}
```

The signed preference determines target magnitude and sign. Neutral phase pulls stimulated tags toward zero rather than preventing all tagging.

```math
\theta=sN,\qquad y=\mathbf{1}\left[R\sum_i w_ix_i\ge\theta\right]
```

General threshold: s times the sum of maximum possible weights (assuming normalized inputs). The threshold is fixed, not recalculated from learned weights. s is a threshold fraction, not actual sparsity. Activation is a binary per-time gate, not a biophysical spike or refractory event.

```math
D=1+\sum_j|z_j|,\quad k=\eta R/D,\quad q_i=kz_i
```

q is signed allocated capacity per unit time. Total absolute allocation Q=sum |q_i| = eta R (D-1)/D <= eta R. The fixed 1 in D is a normalization convention, not tunable.

```math
\dot w_i=[q_i]_+(1-w_i)-[-q_i]_+w_i
```

```math
\dot z_i=\eta Rx_i(p-z_i)-q_i
```

```math
\dot R=\rho(1-R)-c_aRy-c_w\sum_i|q_i|
```

The final assistant proposal introduced R-proportional activation cost to preserve the lower resource bound; the user endorsed the overall numerical direction, but did not separately compare this with the earlier fixed-cost form. Use this as the reference convention. It is a rate, not a fixed energy charge per spike. Resource recovery is continuous. No passive weight or tag decay; no independent association/suppression rates, explicit refractory state, consolidation threshold or biological window parameter. Tags are consumed by allocation even at saturated weights. Consumption is gradual, not an instantaneous reset; in quiescence with positive plasticity and recovery, tags approach zero asymptotically.

## Invariants and numerical method

At the boundaries of w, z, R the vector field points inward or is tangent. For R, Q=0 at R=0; for z, both targeting and consumption point inward. This yields continuous box invariance for well-defined solutions; the discontinuous activation gate needs an explicit numerical convention at threshold crossings.

Freeze coefficients at the start of each substep h and use simultaneous exponential updates (first-order exponential Euler for the coupled system, exact only for each frozen affine equation). Define E(a,h)=-expm1(-a*h), for a>=0. Handle a=0 by retaining the state. Evaluate from one immutable snapshot, including p(t), x(t), y, D, k, q.

- Weight: a_w=abs(q_i), target T_w=1 if q_i>0, 0 if q_i<0. w_new=w+E(a_w,h)*(T_w-w); unchanged when q=0.
- Tag: A_i=eta*R*x_i; a_z=A_i+k; T_z=A_i*p/a_z if a_z>0. z_new=z+E(a_z,h)*(T_z-z). This is the joint frozen targeting/consumption update; do not independently subtract q*h afterward.
- Resources: L=(D-1)/D; a_R=rho+c_a*y+c_w*eta*L; T_R=rho/a_R. R_new=R+E(a_R,h)*(T_R-R). This freezes the coefficient of R, not Q as a constant absolute sink; freezing Q as a sink would lose the lower-bound guarantee.

Targets remain inside their state bounds; each step is a convex combination. Use float64 initially, stable `expm1`, and assertions with tiny roundoff tolerance. No routine clipping to conceal integration errors. Reject invalid parameters/inputs and nonfinite states. Very large products/sums can still overflow; enforce practical finite experimental ranges and check arithmetic. Bound preservation does not ensure accurate oscillatory sampling or stable coupled dynamics. Resolve input events, activation threshold crossings where practical and oscillator phase; refine h until results converge. A reference solver can integrate the original RHS with small steps/event handling; do not assume a unique smooth solution at the hard activation boundary (chattering may occur).

## Execution modes

1. **Reference:** integrate continuous equations with small steps and a validated numerical method, splitting at input discontinuities. Document threshold convention (>=) and limitations near switching surfaces.
2. **Discrete:** use simultaneous frozen-coefficient exponential updates above at each h; output y from the beginning snapshot (or explicitly label endpoint observations).
3. **Windowed weight commits:** keep committed weights fixed for activation within a window; advance tags and resources at substeps, retaining phase- and resource-weighted evidence. Accumulate weight updates in a shadow weight vector, using the same exponential step and the current q at each substep. At the window boundary commit the shadow vector; flush partial final windows explicitly. With one substep per window this equals discrete mode. Shadow weights preserve sign order and bounds, and do not consume tags twice. This is a proposed implementation choice, not a previously agreed exact batch algorithm. It avoids changing activation weights inside the window but still performs O(N) substep operations; it does not guarantee a speedup. Benchmark before optimizing. For larger batching savings, explore ordered affine-map composition or approximate window aggregation separately. A plain sum of signed increments can overshoot, lose sign order or double count evidence. Mean aggregation changes learning speed unless scaled by window duration.

## Validation

- Bounds/invariants under random and extreme finite configurations, all-zero input, all-one input, large N; no NaN/Inf.
- Zero eta: no tag/weight changes or consolidation expenditure. Quiescence with eta>0: resources ultimately approach 1, tags approach 0 and weights stabilize.
- At w=1 with positive tag, or w=0 with negative tag: no further outward weight change, but tags consumed and resources charged.
- Contradictory input phases can reduce/reverse learned weights; no drift with zero tags and no input.
- Competition: Q <= eta R and per-synapse allocation decreases when competing tag magnitudes grow at fixed R.
- Temporal preference: phase-aligned pulses at positive and negative extrema induce opposite changes; intermediate phase targets have intermediate magnitude under matched initial conditions. b=+/-1 yields one-sided preference.
- Activation: for N=100, s=.1 gives theta=10; compare high/low R at same input; measure sustained activation and recovery, not assume exact spike patterns.
- Numerical: compare h, h/2, h/4 to reference; compare windows of 1,2,4,... substeps; exact equality at one substep with same update order. Report trajectory errors and firing-event sensitivity; convergence near switching surfaces may require special handling.
- Measure sparsity, information gain (define metric and input ensemble first), weight selectivity, resource use, saturation, tag lifetime, and runtime. No experimental results are claimed yet.

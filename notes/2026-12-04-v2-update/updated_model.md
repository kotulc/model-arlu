# Resource-regulated neuron — updated model

## Scope and status
This revision supersedes the activation and consolidation rules in the earlier model-dynamics.md; the rest of that model is retained unless explicitly changed below. It is a hypothesis to implement and test, not a validated biological model. Suppression is resource-neutral in the modeled budget, not literally metabolically free.

## Changes and rationale
- Replace the threshold fraction sN with an absolute threshold theta, default 1.0. Use strict > so a single maximally weighted, maximally stimulated synapse cannot activate a neuron with R <= 1. Two inputs are necessary, not necessarily sufficient.
- Replace uniform resource scaling of consolidation with complementary association and suppression capacities: eta*R and eta*(1-R).
- Charge the resource pool only for positive consolidation and activation.
- Retain static oscillatory bias b; do not additionally make it resource-dependent in the first experiment. This separates temporal preference from resource-dependent consolidation.
- Retain signed tags, competitive normalized allocation, and no independent passive decay.

## State and parameters
For N >= 1 inputs, dynamic state consists of weights w_i in [0,1], signed tags z_i in [-1,1], and shared available resource R in [0,1]. Inputs x_i(t) in [0,1] are exogenous; activation y is derived. Time is external.

| Parameter | Domain | Meaning |
|---|---|---|
| eta | finite >= 0 | Shared plasticity rate (inverse time) |
| rho | finite > 0 | Recovery rate (inverse time) |
| c_a | finite >= 0 | Activation drain rate (inverse time) |
| c_w | finite >= 0 | Cost per positively allocated tag unit |
| f | finite > 0 | Oscillation frequency (cycles/time) |
| phi | [0,2 pi) | Phase offset |
| b | [-1,1] | Static oscillatory bias |
| theta | finite > 0, default 1 | Absolute activation threshold |

No new intrinsic parameters or dynamic states. Use z=0, R=1 and configurable initial weights as baseline; explicitly configure timestep and stimulus schedule. Use practical finite parameter ranges to avoid overflow.

## Continuous model
Define [u]_+ = max(u,0).

$$
p(t)=\frac{\sin(2\pi ft+\phi)+b}{1+|b|},\qquad
y=\mathbf{1}\left[R\sum_i w_ix_i>\theta\right].
$$

$$
D=1+\sum_j|z_j|,\qquad
k_+=\frac{\eta R}{D},\qquad k_-=\frac{\eta(1-R)}{D}
$$

$$
q_i=k_+[z_i]_+-k_-[-z_i]_+
$$

$$
\dot w_i=[q_i]_+(1-w_i)-[-q_i]_+w_i
$$

$$
\dot z_i=\eta R x_i(p-z_i)-q_i
$$

$$
\dot R=\rho(1-R)-c_aRy-c_w\sum_i[q_i]_+
$$

Here q is signed allocated consolidation capacity per unit time, not actual weight change. Positive allocation consumes resources even when the weight is saturated, consistent with the earlier convention. Negative allocation consumes its tag but does not debit R. No resource credit is given for suppression.

**Important unresolved distinction:** the last discussion explicitly changed consolidation, not the tag-targeting term. The equation above conservatively retains eta R x_i(p-z_i). At R=0 existing negative tags can consolidate, but new negative evidence cannot be encoded. If the intent is for suppression to respond to fresh stimuli even at zero resource, separately test replacing the tag-targeting coefficient by eta (independent of R), or a sign-dependent targeting rule; neither is yet an agreed change. Do not silently combine modifications.

## Properties and implications
- At theta=1 and strict comparison, N=1 can never activate. With k active inputs, activation requires R sum(w_i x_i)>1; even two full-strength inputs fail at R<=0.5.
- At fixed tags, positive allocation rises linearly with R; negative allocation magnitude falls linearly with R.
- The two potential rates sum to eta, but realized allocation need not be constant: sum(abs(q_i)) <= eta sum(abs(z_i))/D < eta for eta>0. The common denominator preserves competition even between opposing tags.
- All three state bounds are invariant for the continuous dynamics. At R=0 resource derivative is rho; at R=1 it is nonpositive. Weight derivatives point inward; tag targeting and consumption both point inward at the tag boundaries.
- Suppression does not directly restore R; weaker weights may indirectly reduce activation and recovery then dominates.
- Negative tags may persist at high R, especially in quiescence. When R=1 and no input, their consolidation and decay stop. More generally, recovery toward 1 can leave residual negative tags. This differs from the previous asymptotic tag clearance guarantee.
- Resource-regulated negative feedback can potentially yield stable connectivity, cycling, or poor learning depending on stimulus and parameters. None of these outcomes is guaranteed.

## Bound-preserving numerical implementation
Use simultaneous frozen-coefficient exponential Euler updates from one immutable start-of-substep snapshot. Let h>0 and E(a,h)=-expm1(-a*h). For an affine equation du/dt=a(T-u), advance u_new=u+E(a,h)(T-u); if a=0 keep u unchanged.

1. Evaluate p, y, D, k_+, k_-, q from the snapshot.
2. Weight: a=abs(q_i), T=1 if q_i>0 else 0; leave unchanged for q_i=0.
3. Resource: let L_+=sum([z_i]_+)/D; a=rho+c_a*y+c_w*eta*L_+, T=rho/a. Advance R using the affine rule.
4. Tag: A=eta*R*x_i. On each sign region z>=0 or z<=0 the frozen equation is dz/dt=A*p-(A+k_sign)*z. Use a=A+k_sign, T=A*p/a. If the trajectory crosses zero inside h, split the tag update at the crossing and use the other sign coefficient for the remaining time (without recomputing other frozen terms). For z=0, choose the sign of A*p, or retain zero if A*p=0. This is exact for the frozen piecewise-affine tag equation and keeps the tags bounded.
   - A crossing occurs only if initial z and A*p are opposite signs and the candidate endpoint is beyond zero. With a>0 and target T opposite z, crossing time is log1p(-z/T)/a. Continue from zero for h minus crossing time.
   - A simpler first-order approximation freezes k_sign at the initial tag sign for the entire step. It remains bounded but is less accurate near sign changes; document and compare against the piecewise update.
5. Commit simultaneously. Do not subtract q*h separately from the tag update or charge negative q to R.

Use float64, expm1/log1p as appropriate, finite-state checks and assertions with tiny rounding tolerance. Avoid routine clipping. Bound preservation does not guarantee accuracy: refine h relative to phase, input events and threshold switching.

Reference mode: integrate the continuous RHS with small steps and input event splitting. Hard activation switching may chatter; report conventions and convergence limits. Windowed mode: hold committed weights fixed within a window for activation; update tags and resources each substep and accumulate weight updates in a shadow vector using q. Commit at the boundary and flush partial windows; one-substep windows must match discrete mode.

## Experimental plan
Compare baseline (sN and uniform eta*R), absolute-threshold-only, and full revised model under identical seeds/stimuli and matched thresholds when possible.

| Test | Expected diagnostic |
|---|---|
| One active maximal synapse | No activation at theta=1 even with R=1 |
| Two maximal synapses | Activation only for R>0.5 |
| Fixed positive/negative tags, R sweep | Correct complementary allocation curves and shared budget |
| R=0, negative tag | Suppression possible; no resource debit; immediate recovery |
| R=0, fresh stimulus | Retained tagging term produces no new tag at that instant |
| R=1, negative tag, no input | No negative allocation or tag decay |
| Saturated positive weight | Allocation still consumes tag and resources |
| Negative-only allocation, y=0 | Resource trajectory follows pure recovery |
| Opposing tags | Shared denominator reduces per-tag allocation |
| Sustained vs sparse stimulation | Measure activation, resource equilibrium/cycling, selectivity and forgetting |
| Alternating phases / competing patterns | Assess association, interference, resilience and historical tag persistence |
| All-zero input / eta=0 | Verify no unintended updates; characterize residual tags |
| Random and extreme finite states | Bounds, finite arithmetic, step refinement and window equivalence |

Record trajectories of R, y, w, z, Q+ and Q-, activation fraction, tag persistence, weight selectivity, saturation, oscillation amplitude and runtime. Compare h, h/2, h/4 against reference. No results are claimed here.

## Biological motivation and limits
Model R as capacity for growth/consolidation, not an ATP balance. Potentiation entails receptor recruitment and structural growth; depression may reduce future demands but itself requires molecular work. The complementary linear rule and zero suppression debit are engineering hypotheses, not established biological laws.

- [Metabolic constraints on synaptic learning and memory](https://journals.physiology.org/doi/10.1152/jn.00092.2019): estimates plasticity energy costs relative to transmission.
- [Energy matters: presynaptic metabolism and the maintenance of synaptic transmission](https://www.nature.com/articles/s41583-021-00535-8): energetic demands of transmission and remodeling.
- [Synapse-specific structural plasticity that protects and refines local circuits during LTP and LTD](https://pmc.ncbi.nlm.nih.gov/articles/PMC11529630/): coordinated structural strengthening and weakening.
- [Dendritic structural plasticity and neuropsychiatric disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC6442683/): structural and receptor changes associated with LTP/LTD.

The intended abstraction is a local optimizer balancing growth, connectivity and stability through shared resources, phase-sensitive evidence and competitive allocation.

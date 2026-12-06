# Development log — resource-regulated plasticity update

This is the follow-up transcript to the earlier dynamic learning updates discussion. User messages are reproduced verbatim. Assistant responses retain the substantive text and equations; interactive visualizations are represented by descriptive notes. This is a new follow-up log, not a replacement for the earlier historical log.

## Turn 1 — Absolute activation threshold and dynamic trace bias

**User**

Related to the previous conversation about the dynamic learning updates and revised model I have some questions and tweaks: I want to better understand the activation threshold and when testing we found issues with setting the threshold from some derived fraction of weight values due to limited stimulus, my fix is simply setting this value to 1.0 such that at least two synapses would need to receive input to trigger activation. Also I would adjust the model by dynamically setting trace bias based on resource utilization; the idea would be that over utilization of resources would make the bias increasingly negative and vice versa

**Assistant**

Both changes make sense in the context of our revised model. They simplify activation and introduce an additional homeostatic feedback mechanism without requiring additional dynamic state.

### Activation threshold

Previously, we defined the threshold as $\theta=sN$. I would replace this with an absolute, configurable threshold, defaulting to 1.0:

$$
y=\mathbf{1}\left[R\sum_i w_ix_i>1\right]
$$

Since weights, inputs and resources are bounded between 0 and 1, activation requires contributions from at least two synapses.

Note the strict inequality to prevent a single maximally weighted synapse from triggering activation.

This also preserves several desirable properties:
- Independence from total synapse count.
- Greater activation difficulty under resource depletion.
- Dependence on learned associations rather than relative weight distributions.

### Resource-dependent trace bias

The simplest formulation would be to replace the static bias parameter with:

$$
b(R)=2R-1
$$

Retaining our existing trace preference equation:

$$
p(t)=\frac{\sin(2\pi ft+\phi)+b(R)}{1+|b(R)|}
$$

[Interactive visualization: oscillatory trace preference for adjustable resource availability.]

| Resource availability | Bias | Preference |
|---:|---:|---|
| 100% | +1.0 | Association only |
| 75% | +0.5 | Association dominant |
| 50% | 0.0 | Phase-balanced |
| 25% | −0.5 | Suppression dominant |
| 0% | −1.0 | Suppression preference, but no plasticity |

### Emergent regulatory behavior

This introduces a negative feedback loop:

High resource availability → association favored → increased connectivity and activation → resource depletion → suppression favored → reduced connectivity and activation → high resource availability.

**The interesting implication is that synaptic connectivity becomes indirectly regulated by resource availability**, rather than an explicitly prescribed target connectivity or activation rate.

One caveat: because our plasticity rate is already modulated by $R$, severe resource depletion inhibits suppression as well as association. This could be desirable as a metabolic protection mechanism, but we should experimentally validate whether suppression becomes effective before plasticity stalls.

I would start with these two modifications, leave the remaining equations unchanged, and investigate whether a stable operating regime emerges naturally under sustained and intermittent stimulation.

## Turn 2 — Complementary plasticity rates instead of bias

**User**

Ah yes I forgot plasticity is reduced as resources become more scarce, previously we did have a dynamic where suppression increased as resource availability approached zero and association increased as they approached 1.0, that sounds like a better dynamic

**Assistant**

Agreed. I think the better approach is to make **resource availability regulate the balance between association and suppression, rather than uniformly scaling plasticity.**

The simplest formulation is:

$$
\eta_+=\eta R,\qquad \eta_-=\eta(1-R)
$$

[Chart: association rises linearly from zero to one; suppression falls linearly from one to zero as R increases.]

This gives us:

- **Resource abundance:** growth and association.
- **Resource scarcity:** suppression and connectivity reduction.
- **Intermediate availability:** balanced, phase-dependent plasticity.

Total potential plasticity remains constant since $\eta_++\eta_-=\eta$.

I would use this **instead of dynamic trace bias**, not in addition to it initially. This preserves the distinction between temporal preference (oscillatory phase) and homeostatic regulation (resource availability).

The remaining design question is resource accounting: if suppression remains possible at $R=0$, we need to reconsider whether suppression consumes resources in the same way as association. Otherwise, our existing resource bounds would no longer be guaranteed.

## Turn 3 — Resource-neutral suppression

**User**

Good point, I would maybe opt to make suppression resource neutral. What are the implications of that? Does it still make sense for association to draw resources? What is the evidence for and against?

**Assistant**

I think **resource-neutral suppression is a reasonable abstraction**, particularly if we interpret $R$ as available capacity for growth and consolidation rather than strictly as metabolic energy.

It creates an asymmetry between building connectivity and dismantling it, while allowing the neuron to remain adaptive under resource scarcity.

### Evidence for and against

| Mechanism | Supporting evidence | Counterargument |
|---|---|---|
| Resource-consuming association | Long-term potentiation involves protein synthesis, receptor recruitment and structural growth. | Plasticity may be relatively inexpensive compared with synaptic transmission. |
| Resource-neutral suppression | Long-term depression involves receptor removal and structural shrinkage, potentially reducing future metabolic demands. | Receptor removal, signaling and structural remodeling still require energy. |
| Resource-driven regulation | Strengthening some synapses can coincide with weakening others, supporting cellular homeostasis. | There is no established universal linear relationship between resource availability and plasticity direction. |

These findings support the qualitative asymmetry, but not literally cost-free suppression.

Sources cited:
- [Metabolic constraints on synaptic learning and memory](https://journals.physiology.org/doi/10.1152/jn.00092.2019)
- [Energy matters: presynaptic metabolism and the maintenance of synaptic transmission](https://www.nature.com/articles/s41583-021-00535-8)
- [Synapse-specific structural plasticity that protects and refines local circuits during LTP and LTD](https://pmc.ncbi.nlm.nih.gov/articles/PMC11529630/)
- [Dendritic structural plasticity and neuropsychiatric disease](https://pmc.ncbi.nlm.nih.gov/articles/PMC6442683/)

### Proposed model adjustment

Retain our shared allocation denominator:

$$
D=1+\sum_j|z_j|
$$

Modify signed consolidation:

$$
q_i=\frac{\eta}{D}\left(R[z_i]_+-(1-R)[-z_i]_+\right)
$$

And charge resources only for positive allocation:

$$
\dot R=\rho(1-R)-c_aRy-c_w\sum_i[q_i]_+
$$

This preserves our resource bounds and introduces no additional parameters or state variables.

### Implications for emergent behavior

- **Self-regulation:** excessive association depletes resources and shifts plasticity toward suppression.
- **Selective forgetting:** suppression remains possible even under complete resource depletion.
- **Competitive learning:** synapses compete for a shared consolidation capacity.
- **Recovery:** reduced connectivity can indirectly restore resources by reducing activation costs.
- **Potential instability:** alternating periods of growth and suppression could produce oscillatory rather than convergent behavior.
- **Persistence:** negative tags may remain unconsumed when resources fully recover unless subsequently overwritten.

I would test this formulation before introducing any additional regulatory mechanisms.

**Conceptually, we are moving from a resource-constrained learning model toward a resource-regulated structural optimization model.** That seems more aligned with your original hypothesis of neurons as local optimizers balancing connectivity, growth and stability.

## Turn 4 — Documentation request

**User**

great, distill this update and how we got here into .md docs: dev-log.md (transcript) and updated_model.md

## Post-discussion implementation notes

The companion updated_model.md integrates the changes into the previous equations and gives a bounded numerical update. It explicitly flags the unresolved resource scaling of fresh tag formation, and the possibility of residual negative tags during recovery. These are implementation observations, not additional decisions made in the conversation.

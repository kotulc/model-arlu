---
title: Medium
description: "The grid as an adaptive medium: activity moves from cell to cell along learned links, tagged by the moves that brought it, and the links learn from the next frame alone. A control signal offsets the links; interaction and reward are next."
level: Cell
---

# Medium

> An earlier model, kept as written. The current one is [the unit](/models/unit).

The grid is a sheet of cells that activity flows through. A ball lights a pixel; the activity there moves on
to neighbors along links; the links learn where activity should go so that it arrives where the ball shows up
next. A cell's forecast is simply how much activity will reach it. Study and results: [grid
study](/studies/cell/grid#medium); code: `scripts/medium.py`.

| At a glance | |
|---|---|
| A cell holds | Activity, split into channels by tag (state, changes every step) |
| A cell owns | Links to its 8 neighbors and itself, one set per tag (weights, learned slowly) |
| A step | Propagate along the links, keep only what lands on the lit frame, hold 1 per lit cell |
| Learns from | The next frame: no labels, no backprop |
| Forecast | Run the medium k steps ahead without frames; the activity that reaches a cell |
| Control | A one-hot mode offsets every cell's links: the medium learns what each action does |

## Three words to keep apart [#words]

| Word | What it is | Changes | Learned? |
|---|---|---|---|
| **Activity** | An amount sitting in a cell | Every step | No: it is the signal |
| **Tag** (channel) | A label on activity: the move(s) that brought it here. A cell's channels are its activity sorted by tag | Every step, with the activity | No: fixed bookkeeping |
| **Link** (weight) | W[d, e]: how much activity tagged d a cell passes toward neighbor e | Slowly, across episodes | Yes |

The tag is the state; the links are the knowledge. Tags record what just happened, links store what usually
happens next.

![A cell, its channels and its links](/_assets/diagrams/medium-cell.svg "inline")

## Channels and history [#history]

A tag says how the activity got here. How much history it keeps sets the number of channels:

| Tag rule | Channels per cell | Links per cell | Remembers |
|---|---|---|---|
| One step | 9: the last move (8 directions, or none) | 9 × 9 = 81 | The direction just taken |
| Two steps | 9 × 9 = 81: the last two moves | 81 × 9 = 729 | The step pattern of an angled line |
| Blended (λ) | 9: a mix of recent moves | 81 | An average direction, older moves fading by λ per move |

![Tag rules](/_assets/diagrams/medium-tags.svg "inline")

Blended tags with λ = 0.75 are the best rule so far: as good a forecast as two steps with 9 channels instead
of 81, and the strongest lean ([results](/studies/cell/grid#medium)).

Why history matters: an angled line is a mix of pixel steps (↑ ↗ ↑ ↗ …), so the last step alone does not say
which comes next. Two steps, or a blend, do. In all three rules, activity that stays in its cell keeps its tag
(the ball often takes two steps per pixel), and fresh activity has no direction.

## One step [#step]

![One world step](/_assets/diagrams/medium-step.svg "inline")

With activity $a_c[d]$ in cell $c$ under tag $d$, and $c + e$ the neighbor in direction $e$:

```math
\text{sent}_{c \to c+e} = \sum_d a_c[d]\, W_c[d, e], \qquad
a'_{c} = x_c \left(\text{arrived}_c + \epsilon\right), \qquad
a'_c \leftarrow x_c \, \frac{a'_c}{\sum_d a'_c[d]}
```

| Part | Role |
|---|---|
| `sent` | Activity passed on, retagged by its move (and by the tag rule's history) |
| `x_c` | The frame: activity survives only where it is lit |
| `ε` | A little fresh, untagged activity where the frame is lit, so a new ball can start |
| Last step | Each lit cell holds activity 1, shared across its tags: a resource limit that keeps the tag shares readable |

## Learning [#learning]

The links learn by the delta rule toward the next frame (training only, slow, mean over worlds):

```math
\Delta W_c[d, e] \;\propto\; a_c[d]\,\bigl(x_{c+e} - \text{arrived}_{c+e}\bigr)
```

- A link grows where the ball showed up but too little activity was sent there.
- It shrinks where activity was sent but no ball came.
- Only tags that hold activity learn, so the ball's own cells and tags do the learning: activity is the selection.

Hebbian path links within an episode were tried and added nothing: they strengthen where the ball has
been, behind it, and nothing flows back along them. Dropped for simplicity.

## Forecast and test [#forecast]

For horizon k, the medium runs 1 … k more steps without frames; a cell's estimate is the most activity that
reaches it within k steps. In the test, frames are clean and links are frozen; the truth only scores.

## Control signal [#signal]

Every cell also receives a mode (one-hot, e.g. an action). Its links become

```math
L_c = S_c + B_{c,m}
```

S shared across modes, B_m an offset per mode; both learn by the same delta rule, B only while its mode is on
(bias). The alternative, separate links per mode (select), scores the same. A forecast holds the current mode,
so rolling out under each mode answers "what happens if I do this?" ([results](/studies/cell/grid#signal)).

## Acting and its limit [#acting]

Planning on the medium works: roll out each plan, take the best. With the paddle known as own, plans catch 95 %
of balls. What is missing is inside the medium: activity only adds, so a ball's stream and a paddle's stream pass
through each other. "The ball meets the paddle" never happens in the medium, and every way of acting so far had to
rebuild it outside, by splitting activity into own and world ([results](/studies/cell/grid#paddle)).

| Tried | Result |
|---|---|
| Split by lone-cell rollouts, by a learned body map | Works when the split is exact; any leak parks the paddle |
| Linear readouts, values on single-channel features | At chance: the meeting isn't linear in the forecast |
| tanh or coincidence per step (depth in time) | Forecasts intact; breaks the split |

## Next: interaction and reward [#next]

Proposed 2026-12-19: cells learn to predict their future state (links) and reward from the current state and
control signal, by one rule.

| Part | Rule |
|---|---|
| Co-activity | Products of a cell's tagged activity, a_d · a_d′: two streams present at once |
| Reward weights | V_c[d, d′] on co-activity, delta rule toward the next reward; predicted reward = Σ_c V_c · (a_c ⊗ a_c) |
| Further ahead | Roll out under a mode and sum predicted reward; no TD |
| Acting | The plan whose rollout predicts the most reward |
| Stage 2 | Co-activity changes the outflow: L = S + B_m + Σ_d′ a_d′ Q[d′, d, e] |

## Relation to the cell [#relation]

The medium does not contain the [estimator cell](/models/cell); it shares its learning rule. Earlier grid
stages used the cell itself (one per pixel and horizon, tanh estimate, sign targets); the medium replaced it.

| | Estimator cell | Medium link |
|---|---|---|
| Computes | `b + w · x`, bounded by tanh | Activity × link weight; no bias, no squashing |
| Bounded by | tanh around its center | Each lit cell holding activity 1 |
| Learns | A normalized step toward its target (NLMS) | The same normalized step, toward the next frame at the neighbor |
| Target | Set from outside (here: ±1, ball within k steps) | The input itself, one step later |
| Outputs | Estimate and surprise | Activity sent on; the forecast is what arrives |

## What is fixed, what is learned [#fixed]

| Fixed (design) | Learned |
|---|---|
| The 8-neighbor layout, one cell per pixel | Every cell's links W[d, e] |
| The mode signal's form (offsets) | The offsets B_m per mode |
| The tag rule: how a move retags activity, stays keep their tag | |
| Gating by the frame, the fresh ε, holding 1 per lit cell | |
| The forecast readout: activity reaching a cell | |

## Limits [#limits]

- Memory needs the ball in view, unless an echo is on: with `--echo 0.5`, activity where the frame is dark
  carries on at half strength each step, enough to follow a ball through a 4-column occluder
  ([results](/studies/cell/grid#medium)); longer echoes smear.
- Tags suit moving things: other dynamics may need other tag rules.
- Forecasts are activity levels: they rank well (AUC) but are not ±1 decisions.
- No speed: activity moves one pixel a step, so slowing or fast balls are passed or missed.
- No interaction: streams superpose, so collisions, catches and bounces can't be forecast yet.

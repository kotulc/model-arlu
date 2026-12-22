---
title: Space-time medium
description: "A grid of identical cells that watch what changes, listen to each other, and pass what they hold to their neighbors. Two small sets of shared weights decide where everything goes."
level: Cell
---

# Space-time medium

Every pixel is a cell. A cell holds the pixel's value and has one decision to make each step: **where does my
value go next?** It can stay, go to any of its 8 neighbors, or split between them. If every cell decides well, the
values land where the next frame shows them. That is the whole forecast.

Code: `scripts/routing.py`, tested in `scripts/scenes.py`. It follows the [medium](/models/medium) and replaces
its tags and per-cell links.

| At a glance | |
|---|---|
| A cell holds | Its value, the last 4 steps of change around it, and how its value got here |
| All cells share | Two weight maps, F and W: about 12,500 numbers, at any grid size |
| Learns from | The next frame only: no labels, no replay |
| Depth | Recursion: the same cells and weights, used again each round |

![One step](/_assets/diagrams/spacetime-step.svg "inline")

## The words [#words]

| Word | Plain meaning | Numbers per cell | Learned? |
|---|---|---|---|
| **Value** | The pixel's brightness, 0 to 1. The stuff that moves | 1 | No |
| **Change** | ON: how much I just lit up. OFF: how much I just went dark | 2 | No |
| **State** | Everything a cell looks at to decide | 163 | No |
| **Features** | Combinations of state numbers that occur together | 64 | No, computed with F |
| **Scores** | One number per move, any size | 9 | No, computed with W |
| **Shares** | Scores turned into fractions that add up to 1 | 9 | No, computed |
| **Weights F** | Which combinations are worth noticing | shared, 163 × 64 | **Yes** |
| **Weights W** | What each state number and feature says about each move | shared, 227 × 9 | **Yes** |

Everything except F and W is recomputed every step. F and W are the knowledge, the rest is the situation.

### Where did the tags go? [#tags]

In the old medium a tag was a label on activity: "I arrived from the left." One fixed summary of the past. Now:

| Old tag | Replaced by |
|---|---|
| The last move, as a label | **Change memory**: which cells around me lit up or went dark over the last 4 steps |
| Travels with the activity | **Carry**: the 9 shares that moved a value travel with it. "0.9 right, 0.1 stay" is a tag that can express doubt |

## Routing [#routing]

![State, features, scores, shares](/_assets/diagrams/spacetime-routing.svg "inline")

1. **Read** the state: 163 numbers.
2. **Combine.** F turns them into 64 features. A plain sum of votes can't say "lit here now *and* lit on my left
   before"; a feature can.
3. **Score.** State and features vote for or against each of the 9 moves, by their weights in W.
4. **Split.** Softmax turns the scores into shares. A clear lead takes nearly everything.
5. **Move.** Each neighbor receives value × share. A cell's next value is the sum of what arrives.

```math
h = \text{relu}(s\,F), \qquad P = \text{softmax}\bigl([s, h]\,W\bigr), \qquad
\hat{x}_c = \sum_e P_{c-e}[e]\; x_{c-e}
```

- **Nothing is created or lost** (except over the grid's edge), because shares add up to 1. A forecast can blur,
  but it can't fade away or blow up.
- **Everything starts by staying.** Motion has to be learned.
- **Static texture is silent.** It never changes, so it adds nothing to the state and stays put.

## Rounds: cells listen before they move [#rounds]

A cell sees only 3×3 pixels, so some cells of an object are unsure where it is going. Before moving, cells tell
each other their shares, and decide again with that added to their state. Three decisions in all: one alone, two
after listening.

![Rounds](/_assets/diagrams/spacetime-rounds.svg "inline")

Each round carries intentions one cell further, with the same weights. This is the model's depth. In test scenes,
the chance that every cell of an object favors its true move rises from 51 % alone to 64 % after two rounds.

### What happened to affinity? [#affinity]

Affinity was a separate number per pair of neighbors, 0 to 1: "how much do I listen to you?" It had its own weights
and its own learning rule, and averaged the scores of trusted neighbors. Hearing the neighbors' shares as part of
the state does the same job better, with no extra parts.

It also corrected an assumption. Affinity was built on "listen to your own object." The cells, left to learn it,
listen even more to neighbors *across* the object's edge: a neighbor that intends to stay shows where the object
ends.

## Learning [#learning]

When the next frame arrives, each cell looks at the 9 places it could have sent its value to. Where more arrived
than was forecast, its share should have been larger. Say a cell holds 1, sent 0.7 right and kept 0.3, and the ball
went right:

| Move | Did send | Should have sent | Change in score |
|---|---|---|---|
| Right | 0.7 | 1 | +0.3 |
| Stay | 0.3 | 0 | −0.3 |

When several cells send to the same place, they split the credit by how much each one sent.

| Weights | Get the credit | Rule |
|---|---|---|
| W | State numbers and features that were active | active input × change in score |
| F | State numbers behind the features that mattered | active input × (change in score, passed back through W) |

- **Local.** The correction goes back one layer, inside the cell. Nothing travels back between cells, rounds or
  steps.
- **Every round learns** from the same next frame, so every decision is trained to be right by itself. That is why
  the model can run more rounds than it was trained with.
- **Shared.** All cells teach the same F and W: a lesson learned in one place holds everywhere.

## Looking further ahead [#rollout]

Nothing is trained to look ahead. To forecast 8 steps, the model takes its own estimate as the next frame, 8 times.
Errors multiply: 80 % right after one step would leave about 17 % after 8 if every step lost the same share. So
one-step sharpness is the thing to improve.

## How well it works [#scores]

**Overlap**: of the value that arrives somewhere new, how much lands in the right place, 0 to 1. Scenes hold two
patterned objects (2 to 5 pixels a side) moving 1 pixel a step over a patterned background, with two obstacles;
all are new to the model. 2026-12-21, 3000 training steps, 4 seed groups.

| Scene | 1 step | 4 steps | 8 steps |
|---|---|---|---|
| Standard | 0.82 | 0.59 | 0.37 |
| Background scrolls | 0.84 | 0.61 | 0.43 |
| Larger grid (32×32), 4 objects | 0.85 | 0.67 | 0.47 |
| Background twice as strong | 0.72 | 0.47 | 0.27 |
| First object steered by a control signal | 0.74 | 0.44 | 0.22 |
| Mixed speeds, 0.5 to 1 pixel a step | 0.50 | 0.33 | 0.16 |

What each part is worth, standard scene:

| Without | 1 step | 4 steps | 8 steps |
|---|---|---|---|
| Listening rounds | 0.72 | 0.39 | 0.18 |
| Learned features | 0.66 | 0.38 | 0.18 |
| Carry | 0.80 | 0.51 | 0.26 |

For reference, a five-layer network trained by backpropagation on the same input reaches 0.86 at 1 step.

## Limits [#limits]

- **Speed.** At most 1 pixel a step. Mixed speeds below 1 are the weakest case: a cell must work out in which step
  the jump comes.
- **One value per cell.** An object passing over texture hides it, and the hidden value is lost.
- **Nothing can appear.** New objects are always a surprise.

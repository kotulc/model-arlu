---
title: Space-time medium
description: "A grid of identical cells that watch what changes, listen to each other, and pass what they hold to their neighbors. Two small sets of shared weights decide where everything goes and what it turns into."
level: Cell
---

# Space-time medium

> An earlier model, kept as written. The current one is [the unit](/models/unit).

Every pixel is a cell. A cell holds the pixel's value and makes two decisions each step: **where does my value
go next**, and **what does it turn into**? It can stay, go to any of its 8 neighbors, or split between them; with
several colors, a share of each can turn into another. If every cell decides well, the values land where the next
frame shows them. That is the whole forecast.

Code: `scripts/routing.py`, tested in `scripts/scenes.py`. It follows the [medium](/models/medium) and replaces its tags and per-cell
links. The [flow medium](/models/flow) carries the same rules beyond
the grid, and has the [dashboard](/dashboards/flow).

| At a glance | |
|---|---|
| A cell holds | Its value per color, the last 4 steps of change around it, and how its value got here |
| All cells share | Two weight maps, F and W: about 12,500 numbers (one color), at any grid size |
| Learns from | The next frame only: no labels, no replay |
| Depth | Recursion: the same cells and weights, used again each round |

![One step](/_assets/diagrams/spacetime-step.svg "inline")

## The words [#words]

| Word | Plain meaning | Numbers per cell | Learned? |
|---|---|---|---|
| **Value** | The pixel's brightness, 0 to 1, per color. The stuff that moves | 1 per color | No |
| **Change** | ON: how much I just lit up. OFF: how much I just went dark | 2 | No |
| **State** | Everything a cell looks at to decide | 163 | No |
| **Features** | Combinations of state numbers that occur together | 64 | No, computed with F |
| **Scores** | One number per move, any size | 9 | No, computed with W |
| **Shares** | Scores turned into fractions that add up to 1 | 9 | No, computed |
| **Turn shares** | With several colors: what share of each color stays, what turns into another | colors² | No, computed |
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

### Turning: what a value becomes [#turning]

With several colors, W also scores, for each color a cell holds, which color it should become. A softmax makes
these turn shares too, so a value can change color but never grow or vanish. Every value then moves by its move
shares and turns by its turn shares.

| | |
|---|---|
| Starts as | Keep your color: a starting score of 4 for staying the same |
| Learns from | The same next frame and the same rule as the moves (see [learning](#learning)) |
| Test | Objects take the other color when they hit something: on those objects 0.55 of the value arrives in the right color, 0.15 with colors locked |
| Needs | The frame itself and the grid's edge in the state (`--sight 1`): change alone does not show an obstacle ahead |

A cell converts, it never creates: it cannot paint the next frame instead of moving it.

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

Turns learn the same way: where a color should have arrived, its turn share should have been larger.

**Step size.** Each input's step is divided by how active that input is over the whole grid in this step. Busy
and rare inputs, small and large grids then learn at the same pace, with one step size for every scene.

- **Local.** The correction goes back one layer, inside the cell. Nothing travels back between cells, rounds or
  steps.
- **Every round learns** from the same next frame, so every decision is trained to be right by itself. That is why
  the model can run more rounds than it was trained with.
- **Shared.** All cells teach the same F and W: a lesson learned in one place holds everywhere.

## Looking further ahead [#rollout]

Nothing is trained to look ahead. To forecast 8 steps, the model takes its own estimate as the next frame, 8 times.
Errors multiply: 80 % right after one step would leave about 17 % after 8 if every step lost the same share. So
one-step sharpness is the thing to improve.

## Memory [#memory]

Optional (`--hidden 1`): each cell also keeps, per color, what it saw around it when it was last quiet. Reading
the memory does not use it up; the turn shares learn when to bring it back into view.

| Tried | Result |
|---|---|
| Cells learn when to hide value | Fails: hiding becomes an excuse when unsure; value leaks away |
| What should be seen but is not is hidden | Fails: brightness has no identity, background is counted as object |
| **Remember what was here when quiet** | Behind a leaving object 0.59 of the background returns (0.15 without), two colors; rollouts gain little |

## How well it works [#scores]

**Overlap**: of the value that arrives somewhere new, how much lands in the right place, 0 to 1. Scenes hold two
patterned objects (2 to 5 pixels a side) moving 1 pixel a step over a patterned background, with two obstacles;
all are new to the model. 2026-12-21, 3000 training steps, 4 seed groups.

| Trained on | Tested on | 1 step | 4 steps | 8 steps |
|---|---|---|---|---|
| Standard | Standard | 0.80 | 0.54 | 0.31 |
| Standard | Larger grid (32×32), 4 objects | 0.81 | 0.59 | 0.39 |
| Standard | Background twice as strong | 0.70 | 0.45 | 0.27 |
| Standard | Background scrolls | 0.39 | 0.35 | 0.29 |
| Colors switch on a hit | Same | 0.68 | 0.47 | 0.30 |
| Two colors, memory | Same | 0.77 | 0.51 | 0.30 |
| Mixed speeds, 0.5 to 1 pixel a step | Same | 0.53 | 0.36 | 0.16 |

Same weights at any grid size; a scene it never saw (scrolling) is not handled. References on the standard scene:
the same design trained by full backprop 0.84 / 0.61 / 0.38; a five-layer network trained by backprop
0.88 / 0.70 / 0.49.

What each part is worth, standard scene (each trained without it, earlier step rule):

| Without | 1 step | 4 steps | 8 steps |
|---|---|---|---|
| Listening rounds | 0.72 | 0.39 | 0.18 |
| Learned features | 0.66 | 0.38 | 0.18 |
| Carry | 0.80 | 0.51 | 0.26 |

Trained with 2 rounds and run with none: 0.63 / 0.29 / 0.10; run with 8: 0.76 / 0.48 / 0.28.

## Settings [#settings]

Each setting was varied alone, about ¼× to 4× its default (800-step screens). None needs tuning:

| Setting | Default | Works across | Needs |
|---|---|---|---|
| Step size | 2 | 1 – 4 | |
| Starting score for staying | 6 | 2 – 9 | above 0: motion starts from rest |
| Floor of the forecast in truth ÷ forecast | 0.01 | 0.003 – 0.3 | |
| Random start of F | 1 | 0.25 – 4 | above 0: features must differ |
| Steps of change remembered | 4 | 1 – 8 | |
| Features | 64 | 32 – 128 | |
| Rounds | 2 | 1 – 4 | at least 1 |

All are in units of the 0..1 signals.

### Tried and not adopted [#tried]

| Idea | Result |
|---|---|
| Messages: 8 extra numbers neighbors hear, taught by the listener one hop back | +0.02 at 1 step; untaught, nothing |
| Messages kept into the next step | Nothing; unbounded ones run away |
| Seeing 5×5 instead of 3×3 | 0.83 / 0.63 / 0.41 for twice the time |
| Learning on its own rollouts | At most +0.02 at 8 steps |
| Backprop through 8 rollout steps (5-layer network) | Worse at 1 step, no better at 8 |

## Limits [#limits]

- **Speed.** At most 1 pixel a step. Mixed speeds below 1 are the weakest case: a cell must work out in which step
  the jump comes.
- **One value per cell.** An object passing over texture hides it; memory brings back only what stood still.
- **Only what it was shown.** Trained without a moving background, it fails on one.
- **Nothing can appear.** New objects are always a surprise.

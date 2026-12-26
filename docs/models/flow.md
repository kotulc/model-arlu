---
title: Flow medium
description: "The space-time medium on any graph: nodes decide where their value goes and what it turns into, and help each other through coarser levels. It adds levels and memory only where they pay; readers and a content match answer questions. One configuration, twelve domains."
level: Cell
---

# Flow medium

> An earlier model, kept as written. The current one is [the unit](/models/unit).

The [space-time medium](/models/spacetime) freed from the pixel grid. Its cells become **nodes with positions**, linked
to the nodes near them. Each node still makes two decisions per step: **where does my value go**, and **what does it
turn into**? The same rules then run on moving shapes, random graphs, video, digits, citations, memory puzzles and spoken digits.

Code: `scripts/flow.py` (forecasts), `scripts/codes.py`, `scripts/reader.py` and `scripts/match.py` (answers); all domains at once: `scripts/suite.py`. See it run in the [dashboard](/dashboards/flow).

| At a glance | |
|---|---|
| Runs on | Any nodes with positions and links; positions may be made up |
| Learns from | The next frame, and the answers to questions: no replay, no error sent through the layers or back through time |
| New here | Scored edges, levels, copies, growth, codes, readers, matching |
| Unchanged | Change memory, carry, rounds, the learning rule ([space-time medium](/models/spacetime#learning)) |

## Scored edges [#edges]

A grid cell has a weight per neighbor. A node in a graph can't: the number of neighbors varies. It works with the shape
of its neighborhood instead.

| Step | Grid | Any graph |
|---|---|---|
| Read | One number per neighbor | Six summaries per signal: total, centre (2), spread (3) |
| Decide | One score per move | Six coefficients; an edge's direction and length turn them into its score |
| Share | Softmax over 9 moves | Softmax over the node's own links |

## Levels [#levels]

About four neighboring nodes form a cluster, and the clusters form a coarser graph running the same model.

| Direction | What travels |
|---|---|
| Up | The cluster's mean value, and its nodes' mean features |
| Down | The cluster's intention: where it goes, what it turns into |
| Extra move | "Go with my cluster": a node can hand its value to the cluster's decision |

Each level learns from its own next frame, so no level waits for another's error.

Clusters extend a node's reach: with objects moving 2 pixels a step, one-step overlap is 0.61 with them and 0.43 without
(1,500 steps, 4 copies each).

## Copies [#copies]

A node sees its last 4 changes. To remember longer, it keeps 6 **copies** in a chain; nothing about them is learned.

1. The first copy shows the node's value a step ago; each other one shows what the copy before it showed a step ago.
2. While there is nothing to copy (the value is empty), a copy keeps what it has.
3. Nodes also read what they and their neighbors forecast a step ago for now.

Rule 1 answers "what was here 5 steps ago?", rule 2 "what was the cue?", and rule 3 helps with "is it still on?".

## Growth [#growth]

A medium starts with one level and no copies. The next parts are on **trial**:

1. Each step they work in a random half of the runs, and learn there.
2. They stay if, twice in a row, the runs with them erred less by two standard errors.
3. If not, twice as many are tried; when all have been, one again, for twice as long.

Fast objects make it add a level, a delay makes it add copies, and slow objects usually nothing ([results](/archive/unit-plan#step3)).

## Codes [#codes]

To recognize things, each node names what it sees, without a teacher. Forecasts don't use the names; readers do.

1. A layer stores **samples** of its input: one random active input more each step, up to 128. They are never adjusted.
2. A node's code is the nearest sample.
3. The next of three layers does the same with the codes around the node, so codes describe ever larger patterns.

Samples do as well as learned averages, and forecasts do as well without codes ([study](/studies/cell/frozen#still)).

## Readers [#readers]

A reader answers questions about the whole scene: which digit, which word? It turns what the nodes see and recognize into
votes and adds them up. Every node has its own weights.

- **Teacher:** the error of the sum, one number per answer, sent to every voting node. This is the model's only global signal.
- **Two readers learn side by side,** one of the codes, one of what the nodes see. The one that guessed best before being told
  answers; later guesses count more. Codes win on sound and digits.

## Matching [#matching]

Questions about one node (which topic has this paper? what is three links away?) are answered by the nodes themselves.

1. A node compares all it holds with all each neighbor holds, and gives the best matches the largest share.
2. It reads what they hold and what they **last said**, and says the shared result.
3. This repeats with the same weights. Shown one and two rounds, it answers chains of eight.

A match earns credit by how much its suggestion helped the right answer. No error passes to an earlier round.

## One configuration, twelve domains [#scores]

Short screens, 2026-12-23, the same settings everywhere: the defaults below. Backprop had similar
budgets, not identical ones: the ConvLSTM 300 updates against 150, the graph network 200 passes against 10. **Bold** is best.

| Domain | Score | Flow medium | Trained by backprop | Simple rule |
|---|---|---|---|---|
| Moving shapes | Overlap, 1 / 4 / 8 steps | 0.69 / 0.41 / 0.21 | Not run at this budget | |
| Discs on a random graph | Overlap, 1 / 4 / 8 steps | **0.37 / 0.20 / 0.07** | Graph network 0.31 / 0.04 / 0.00 | |
| Moving digits (video) | Squared error, 1 / 10 steps, lower is better | **67** / 193 | ConvLSTM 122 / **156** | Copy the last frame 128 / 295; empty frame 170 / 169 |
| Digits | Accuracy, 6,400 images | **0.91** | Two-layer network 0.87, one layer 0.81 | |
| Spoken digits | Accuracy, 2,700 clips | **0.98** | Two-layer network 0.89, one layer 0.84, GRU 0.67 | |
| Citations (Cora) | Accuracy | 0.78 | Graph network **0.81**, words only 0.55 | Spread the labels 0.70 |
| Hold / delay 5 / recall | Accuracy, chance 0.50 | 0.89 / **1.00 / 1.00** | GRU **1.00** / 0.97 / **1.00** | |
| Two tasks in turn | First task kept, accuracy | **0.87** (one of 4 seeds forgot) | GRU 0.51 | |
| Lookups: clean / noisy keys | Accuracy at the worst depth of 1 to 8 | 1.00 / 0.97 | Not run | |

Ten steps ahead on video, the medium is worse than forecasting nothing: values keep their brightness but land in the
wrong place.

The short budget also favors the medium. Trained longer (an earlier version, 2 levels, no copies):

| Domain | Flow medium | Trained by backprop |
|---|---|---|
| Discs, 1 / 4 / 8 steps | **0.44** / 0.32 / 0.14 | Graph network, best step size per column 0.40 / 0.32 / **0.15** |
| Video, 1 / 10 steps | 58 / 201 | ConvLSTM **57** / **138** |

## Settings [#settings]

| Setting | Default | Note |
|---|---|---|
| Levels (`--levels`) | At most 9 | A level of 9 nodes or fewer is the last |
| Code layers, samples | 3, 128 | For readers only. 4 layers were no better on digits |
| Rounds, features, memory, step size | 2, 64, 4, 2 | Not sensitive on the grid version ([sweep](/models/spacetime#settings)) |
| Copies (`--copies`) | At most 6 | How far back a chain reaches |
| Growth (`--grow`, `--span`) | On, 50 steps | 0 uses all levels and copies; the span is the length of the first trial |
| Sight (`--sight`) | Off | Nodes also see the frame itself |
| Messages (`--talk`) | Off | Extra signals between nodes; no clear gain for twice the time |

## Limits [#limits]

| Limit | Detail |
|---|---|
| Memory has a length | 4 changes and 6 copies; only a value followed by nothing is kept longer |
| Large graphs | Cost per node is flat up to 25,600 nodes ([scale](/archive/unit-plan#step6)), but a node with very many links would slow all others |
| Copies cost robustness | Trained with all six: one step ahead 0.54 on a strong background (0.58 without), 0.41 on a moving one (0.46). One run |
| Growth can be late | Delay 5: 0.85 after 300 steps, 1.00 after 1,000 |
| Large batches can stall learning | Delay 5 after 600 steps: 1.00 with 8 runs side by side, 0.78 with 32. The task gives no first direction, so noise has to find it |
| Codes are large | Samples hold far more numbers than the weights that forecast |
| Readers are tied to their nodes | A reader of a whole scene can't move to a graph of another size |
| Long forecasts | Errors multiply; 10 steps ahead on video, an empty frame scores better |

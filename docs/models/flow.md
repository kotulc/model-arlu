---
title: Flow medium
description: "The space-time medium on any graph: nodes decide where their value goes and what it turns into, help each other through coarser levels, and learn features by competition. One model, five domains."
level: Cell
---

# Flow medium

The [space-time medium](/models/spacetime) freed from the pixel grid. Its cells become **nodes with positions**, linked
to the nodes near them. Each node still makes two decisions per step: **where does my value go**, and **what does it
turn into**? The same rules then run on moving shapes, random graphs, video, digits and citations.

Code: `scripts/flow.py`; all domains at once: `scripts/suite.py`. See it run in the [dashboard](/dashboards/flow).

| At a glance | |
|---|---|
| Runs on | Any nodes with positions and links; positions may be made up |
| Learns from | The next frame only: no replay, no error sent through the layers or back through time |
| New here | Scored edges, levels, codes |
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
| Up | The cluster's mean value, and its nodes' mean features and codes |
| Down | The cluster's intention: where it goes, what it turns into |
| Extra move | "Go with my cluster": a node can hand its value to the cluster's decision |

Each level learns from its own next frame, so no level waits for another's error.

Clusters extend a node's reach: with objects moving 2 pixels a step, one-step overlap is 0.61 with them and 0.42 without
(1,500 steps, 4 copies each).

## Codes [#codes]

Under the decisions sit three layers of features learned by **competition**, without any teacher.

1. A node compares what it sees with a set of **prototypes**. The nearest wins; that is its code.
2. The next layer does the same with the codes around the node, so codes describe ever larger patterns.
3. A prototype moves to the average of everything it has won.

**Growing.** A layer starts with one prototype and adds one random active input each step, until its memory is full
(128).

| Way to start prototypes | Scenes, 4 steps | Digits | Cora |
|---|---|---|---|
| **One random input a step** | **0.39** | **0.69** | **0.75** |
| All 128 at the start | 0.41 | 0.74 | 0.69 |
| The worst-matched input each step | 0.38 | 0.72 | 0.75 |

Runs differ by about 0.02. Growing costs a little on scenes and digits, and avoids the loss on Cora. The two growing rules
are close, so the simpler one stays.

## One model, five domains [#scores]

Short screens, a few minutes per domain, 2026-12-22. References had similar budgets, not
identical ones: digits had the same images, the ConvLSTM 300 updates against 150, the Cora networks 200 passes against 60.
**Bold** is best.

| Domain | Score | Flow medium | Trained by backprop | Simple rule |
|---|---|---|---|---|
| Moving shapes | Overlap, 1 / 4 / 8 steps | 0.68 / 0.38 / 0.20 | Not run at this budget | |
| Discs on a random graph | Overlap, 1 / 4 / 8 steps | **0.38 / 0.20 / 0.07** | Graph network 0.31 / 0.04 / 0.00 | |
| Moving digits (video) | Squared error, 1 / 10 steps, lower is better | **61** / 195 | ConvLSTM 122 / **156** | Copy the last frame 128 / 295; empty frame 170 / 169 |
| Digits | Accuracy, 6,400 images | 0.69 | Two-layer network **0.87**, one layer 0.81 | |
| Citations (Cora) | Accuracy | 0.75 | Graph network **0.81**, words only 0.55 | Spread the labels 0.70 |

Ten steps ahead on video, the medium is worse than forecasting nothing: values keep their brightness but land in the
wrong place.

The short budget also favors the medium. Trained longer (the medium without codes, except on digits):

| Domain | Flow medium | Trained by backprop |
|---|---|---|
| Discs, 1 / 4 / 8 steps | **0.44** / 0.32 / 0.14 | Graph network, best step size per column 0.40 / 0.32 / **0.15** |
| Video, 1 / 10 steps | 58 / 201 | ConvLSTM **57** / **138** |
| Digits, 60,000 images (with codes) | 0.91 | Not run at this budget |

## Naming things by coloring [#coloring]

Classes need no extra part. A digit enters as ink of one color, and the next frame shows the same ink in the color of
its class. Each pixel learns what its ink turns into; the color holding the most ink is the answer. Papers in the
citation graph are labeled the same way.

## Settings [#settings]

| Setting | Default | Note |
|---|---|---|
| Levels | 2 | 5 for digits, 1 for Cora: still chosen per domain |
| Code layers | 3 | 4 were no better on digits |
| Most prototypes | 128 | A memory limit; one is added per step, so short runs use fewer |
| Rounds, features, memory, step size | 2, 64, 4, 2 | Not sensitive on the grid version ([sweep](/models/spacetime#settings)) |
| Messages (`--talk`) | Off | Extra signals between nodes; no clear gain for twice the time |

## Limits [#limits]

| Limit | Detail |
|---|---|
| No lasting memory | Nothing older than the last 4 steps of change is kept: at chance (0.47 to 0.49) on three memory puzzles that a GRU trained by backprop solves (0.97 to 1.00) |
| Codes are large | About 200,000 prototype numbers per level, against 10,000 weights at the finest level on scenes |
| Codes don't help everywhere | Clear gain on digits, small on scenes, none on Cora |
| Slow to learn classes | Behind backprop on digits at the same number of images |
| Long forecasts | Errors multiply; 10 steps ahead on video, an empty frame scores better |
| Levels are set by hand | Made-up positions (Cora) don't form useful clusters |

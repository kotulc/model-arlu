# model-arlu

**A cellular automaton that learns:** many copies of one minimal cell, each seeing only its neighbors and its own past, each learning from its own error. The search is for the smallest such cell that learns quickly in many domains ([vision](docs/vision.md)).

Two models today: **[the mind](docs/models/mind.md)** learns to act, and **the unit** does scenes and puzzles.

## The unit

One kind of node, **the unit**, repeated at every place of a graph. It sees only its neighbors and its own memory, forecasts
what comes next, and learns from its own error: no replay, and no backprop between nodes, rounds or steps.

The question behind it: how far does local, one-step learning get, and what must a node remember to do without backprop?

## Where it stands

| Question | Result, 2026-12-27 |
|---|---|
| Puzzles and memory? | 12 of 14 puzzles at 1.00, mazes 0.96, majority 0.99; three memory streams at 0.99 to 1.00 |
| Moving scenes? | Shapes, graphs and video with the same setting; shapes lose 0.02 to 0.05 against the earlier scene model |
| Does it size itself? | Mostly: a part stays if it pays twice. It can come late |
| One small rule for many cells? | [Mazes](docs/models/mind.md) at 0.98 from cells that hear only their neighbors; taught on 5 x 5, 0.95 on 12 x 12 |
| Act? | The unit: four of four planned tiny worlds. [The mind](docs/models/mind.md): all 14, small games, and Atari 100k at a median of 0.31 (deep Q-learner DER 0.16, SPR 0.42) |
| How long does a full check take? | 13 minutes on a laptop, 1.5 for a quick one |
| Value of an action? | Forecast from one life: 0.98, 0.97 and 0.93 of it explained in three tiny worlds |
| Next | More of Atari; one model for all ([plan](docs/plan.md)) |

Start with the [overview](docs/overview.md), then [the unit](docs/models/unit.md).

## Usage

Run with the GPU environment's Python; `one_run.py` needs no packages:

```bash
python scripts/live.py                           # the mind in tiny worlds and small games
python scripts/unit.py --steps 900               # moving shapes
python scripts/riddles.py --puzzles majority     # puzzles (all 14 without the option)
python scripts/one_run.py                        # two ways growth can judge a part, seconds
python scripts/dashboard.py                      # build the site
```

GPU setup (ROCm, CUDA or DirectML): [guide](docs/guide.md#gpu). The site is built with the pinned
[mndsite](https://github.com/kotulc/mndsite) release via `npx` (Node required).

## Documentation

| Page | Contents |
|---|---|
| [Vision](docs/vision.md) | What we are building towards: the cell, and what counts as emergent |
| [Overview](docs/overview.md) | The model today: parts, scores, weaknesses |
| [The unit](docs/models/unit.md) | How a node reads, decides, learns and grows |
| [Plan](docs/plan.md) | What comes next, and how each step is judged |
| [Introduction](docs/introduction.md) | Goal, direction, principles |
| [Models](docs/models/index.md) | The unit and the earlier models |
| [Ideas](docs/archive/ideas.md) | What to reconsider, what is closed |
| [Studies](docs/studies/index.md) | Experiments by level |
| [Dashboards](docs/dashboards/index.md) | Interactive views |
| [Guide](docs/guide.md) | Commands, code map, recording a study, GPU |
| [Archive](docs/archive/index.md) | Single-neuron models v0 to v3, their studies, early background |

## Layout

| Path | Purpose |
|---|---|
| [scripts/](scripts/) | The unit (`unit.py`) and the experiments, one per study |
| [arlu/](arlu/) | Earlier circuits, populations and ball worlds |
| [results/](results/) | Saved records behind each study |
| [docs/](docs/) | Site content |
| [site/components/](site/components/) | Dashboards |

## Earlier work

The circuit, population and agent model (`arlu/circuit.py`, `arlu/grid.py`) solves 98% of starts on twelve logic
and memory puzzles and acts in 14 tiny worlds; it is the one to beat at acting. The models
for moving scenes (`scripts/flow.py`, `spacetime.py`, `medium.py`) came between it and the unit. Older models are at tags `model-v0`,
`model-v1` and `model-v2`.

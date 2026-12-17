# model-arlu

Grids of simple learning cells that anticipate a moving world and flag what they haven't seen. They are built to run
as GPU tensors and to scale from pixel grids to volumes and stacked layers.

![A ball crosses the grid; target cells lie ahead of it; each cell sums the frames into a drive and outputs a graded
estimate and a surprise](docs/_assets/diagrams/ball-cell.svg)

## Direction

| Principle | Detail |
|---|---|
| One simple cell | A weighted sum with fixed sign targets (−1 or +1), learned before the tanh |
| Two outputs | A graded estimate, tanh(drive), and a surprise for inputs it hasn't seen |
| Two time scales | Short term: familiarity bounds. Long term: weights |
| Noise in training only | Fresh every step, scale drawn per episode |
| Grids of cells | One cell per pixel and horizon, own weights, all updates as tensor operations |
| Worlds that need sharing | Ball worlds of growing difficulty, from a straight crossing to a paddle |

Plan and working assumptions: [Grid study](docs/studies/cell/grid.md).

## The cell

| Step | Rule |
|---|---|
| Drive | d = w · x + b over the frame(s), plus noise while training |
| Estimate | y = tanh(d) |
| Surprise | s = \| \|d\| − 1 \| / β; above 1 means unfamiliar |
| Long term | w ← w + η (T − d) x, with T ∈ {−1, +1} |
| Short term | β ← running mean of \| \|d\| − 1 \| on seen inputs |

## Worlds

| World | Tests | Stage |
|---|---|---|
| straight | Input → sign mapping; noise | 1 (now) |
| bounce, wave, reversal | Horizons, memory, relearning | 2 |
| 3D trajectory, paddle | Volumes, hidden state, acting | 3 |

Still to be specified: stacks of cells per input with wave-like selection, layers, pooling into larger cells, and a
control-signal bias.

## Usage

Stage 1 (run with the GPU environment's Python):

```bash
python scripts/grid.py --low 0 --balance          # stage 1 screen on the straight world
python scripts/grid.py --frames 2 --horizons 1 2 4 8
python scripts/dashboard.py                     # build the site and open the dashboards
```

GPU setup (ROCm, CUDA or DirectML): [guide](docs/guide.md#gpu). The site is built with the pinned
[mndsite](https://github.com/kotulc/mndsite) release via `npx` (Node required).

## Documentation

| Page | Contents |
|---|---|
| [Grid study](docs/studies/cell/grid.md) | Current study: plan, assumptions, tests |
| [Introduction](docs/introduction.md) | Earlier goal, levels, status |
| [Models](docs/models/index.md) | The earlier cell, circuit, population and agent |
| [Ideas](docs/ideas.md) | What to reconsider, what is closed |
| [Studies](docs/studies/index.md) | Experiments by level |
| [Dashboards](docs/dashboards/index.md) | Interactive views |
| [Guide](docs/guide.md) | Commands, code map, recording a study, GPU |
| [Archive](docs/archive/index.md) | Single-neuron models v0 to v3, their studies, early background |

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | Models: `balls.py` and `field.py` (new), earlier circuits and populations |
| [scripts/](scripts/) | Experiments, one per study |
| [results/](results/) | Saved records behind each study |
| [docs/](docs/) | Site content |
| [site/components/](site/components/) | Dashboards |

## Earlier work

The circuit, population and agent model (`arlu/circuit.py`, `arlu/grid.py`) solves 98% of starts on twelve logic
and memory puzzles and acts in 14 tiny worlds; it stays as the yardstick. Older models are at tags `model-v0`,
`model-v1` and `model-v2`.

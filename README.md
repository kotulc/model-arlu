# model-arlu

A grid of cells as an adaptive medium: activity flows from cell to cell along learned, direction-tagged links,
and the links learn from the next frame alone. Running the medium forward forecasts a moving world; a control
signal offsets the links, so the medium can forecast what each action does. Built as GPU tensors.

![One world step of the medium](docs/_assets/diagrams/medium-step.svg)

## Where it stands

| Question | Result |
|---|---|
| Forecast a moving ball? | Near AUC h8 0.79, leaning ahead (+0.68), in seconds, across nine worlds |
| Use a control signal? | Mode offsets on the links: next step exact, h4 0.90 → 0.96 |
| Act? | Plans catch 95 % of balls when told which activity is its own; telling own from world is open |
| Next | Interaction between streams (co-activity), reward as a signal the cells learn to predict |

Model: [Medium](docs/models/medium.md). Study: [Grid study](docs/studies/cell/grid.md).

## Usage

Run with the GPU environment's Python:

```bash
python scripts/medium.py --unit --blend 0.75 --slow-rate 5 --steps 3000        # straight ball
python scripts/medium.py --world joystick --signal bias --unit --blend 0.75 --slow-rate 5 --steps 3000
python scripts/medium.py --world paddle --signal select --modes 3 --unit --blend 0.75 --slow-rate 5 \
    --steps 3000 --crisp --noise 0                                               # acting
python scripts/dashboard.py                                                      # build the site
```

GPU setup (ROCm, CUDA or DirectML): [guide](docs/guide.md#gpu). The site is built with the pinned
[mndsite](https://github.com/kotulc/mndsite) release via `npx` (Node required).

## Documentation

| Page | Contents |
|---|---|
| [Medium](docs/models/medium.md) | The current model |
| [Grid study](docs/studies/cell/grid.md) | Current study, distilled; full log in the archive |
| [Introduction](docs/introduction.md) | Earlier goal, levels, status |
| [Models](docs/models/index.md) | The earlier cell, circuit, population and agent |
| [Ideas](docs/archive/ideas.md) | What to reconsider, what is closed |
| [Studies](docs/studies/index.md) | Experiments by level |
| [Dashboards](docs/dashboards/index.md) | Interactive views |
| [Guide](docs/guide.md) | Commands, code map, recording a study, GPU |
| [Archive](docs/archive/index.md) | Single-neuron models v0 to v3, their studies, early background |

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | `balls.py` (ball worlds), `field.py`, earlier circuits and populations |
| [scripts/](scripts/) | Experiments, one per study |
| [results/](results/) | Saved records behind each study |
| [docs/](docs/) | Site content |
| [site/components/](site/components/) | Dashboards |

## Earlier work

The circuit, population and agent model (`arlu/circuit.py`, `arlu/grid.py`) solves 98% of starts on twelve logic
and memory puzzles and acts in 14 tiny worlds; it stays as the yardstick. Older models are at tags `model-v0`,
`model-v1` and `model-v2`.

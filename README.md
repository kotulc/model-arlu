# model-arlu

One simple learning cell and one strategy for growing and selecting circuits, applied to any problem, with
no architecture designed in advance.

| Level | What it is | What it adds |
|---|---|---|
| [Cell](docs/models/cell.md) | One weighted sum with a bounded output | Learns toward a target; notices surprise |
| [Circuit](docs/models/circuit.md) | 12 cells wired at random | Logic, state, memory |
| [Population](docs/models/population.md) | Many members that all learn; the most accurate answers | Reliability, specialization, building on what is known |
| [Agent](docs/models/agent.md) | Several populations, each with its own question | Predicts, values, acts |

Circuits solve 98% of starts on twelve logic and memory puzzles, stack skills six levels deep, and learn to
act in all 14 tiny worlds.
[Where it stands and what's next](docs/introduction.md#status).

## Quick start

```bash
python scripts/recipe.py puzzles # circuits that predict (also: life, questions, joint, catch)
python scripts/act.py           # the same circuits that act in tiny worlds
python scripts/suite.py         # the planning agent on four games
python scripts/dashboard.py     # build the site if needed and open the cell dashboard
```

The site is built with the pinned [mndsite](https://github.com/kotulc/mndsite) release via `npx` (Node
required); set `MNDSITE` to a local checkout to use that instead. A rebuild takes about a minute.

## Documentation

| Page | Contents |
|---|---|
| [Introduction](docs/introduction.md) | Goal, levels, status, next steps |
| [Models](docs/models/index.md) | The four levels, shared rules, decisions |
| [Ideas](docs/ideas.md) | What to reconsider, what is closed |
| [Studies](docs/studies/index.md) | Experiments by level |
| [Dashboards](docs/dashboards/index.md) | Interactive views |
| [Guide](docs/guide.md) | Commands, code map, recording a study, GPU |
| [Archive](docs/archive/index.md) | Single-neuron models v0 to v3, their studies, early background |

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | Cells, circuits, pools, agent |
| [scripts/](scripts/) | Experiments, one per study |
| [results/](results/) | Saved records behind each study |
| [docs/](docs/) | Site content |
| [site/components/](site/components/) | Dashboards |
| [notes/](notes/) | Source notes of the early models (not published) |

Earlier models are at tags `model-v0`, `model-v1`, and `model-v2`. `arlu.checks` and `arlu.experiments` target
v2 and don't run on the current code.

# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one neuron that keeps its activity and
synapses sustainable. Novel input bursts; familiar input settles into steady rhythmic firing.
Firing depresses the synapses that drove it and, with firing hysteresis, a rhythm emerges; the
weights learn toward a target drive that rises with fresh input and is drained by firing. Current model: [v3](docs/models/v3/index.md) (draft, branch `model-v3`).

**Current focus:** what cells can compute rather than biological fidelity. Small random circuits of one
simple cell learn side by side and the most accurate answers; see
[circuits and populations](docs/models/candidates/circuits.md). The sections below describe the
earlier single-neuron model unless noted.

```bash
python scripts/prune.py         # circuits that predict: puzzles (also: catch, change)
python scripts/act.py           # circuits that act: tiny worlds
python scripts/suite.py         # the agent on four environments
```

## Quick start

```bash
python scripts/dashboard.py     # open the dashboard (builds the site when sources change)
python -m arlu.checks           # property checks (v2; not yet ported to v3)
python -m arlu.experiments      # single-unit experiments (v2; not yet ported to v3)
python scripts/parity.py        # check the browser port matches the Python model
```

The dashboard is a page of the static site, built with the pinned
[mndsite](https://github.com/kotulc/mndsite) release via `npx` (Node required); set `MNDSITE`
to a local checkout to build with that instead.
The first launch, and any launch after editing `docs/`, `site/`, or `configs/`, rebuilds
in about a minute; otherwise it opens immediately. Use `--build` to force a rebuild.

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | Python reference model, stimuli, simulation, checks, experiments |
| [results/](results/) | Saved check and experiment records behind each study |
| [notes/](notes/) | Source notes behind each model version (not published) |
| [configs/default.json](configs/default.json) | Default parameters shared by Python and the dashboard |
| [site/components/](site/components/) | Browser port of the model and the dashboard |
| [scripts/dashboard.py](scripts/dashboard.py) | Build if needed, serve, and open the dashboard |
| [scripts/parity.py](scripts/parity.py) | Python vs browser agreement check |
| [docs/](docs/) | Site content (below) |

## Documentation

| Page | Contents |
|---|---|
| [Introduction](docs/introduction.md) | Overview, key concepts, definitions |
| [Dashboard](docs/dashboard.mdx) | Run protocols on the neuron; experiment cards reproduce findings |
| [Overview](docs/framework/overview.md) | Components of the framework and how they connect |
| [User guide](docs/framework/user-guide.md) | How the framework fits together, inspecting runs, making changes |
| [Models](docs/models/index.md) | Every model version: equations, rationale, design log, code tag |
| [Studies](docs/studies/) | Dated experiment results, failure modes, open questions |
| [Background](docs/background/index.md) | Research hypothesis, plasticity model, roadmap |

## Status

Circuits and populations are the active work ([state and open questions](docs/models/candidates/circuits.md)).
The single-neuron model is paused at Phase 1, v3 (draft): a purely continuous rework with seven parameters.
The model and dashboard are ported; checks, experiments, and a study are not yet. v2 is
pinned at tag `model-v2` with its [baseline study](docs/studies/v2-baseline.md); earlier
models are at tags `model-v0` and `model-v1`.

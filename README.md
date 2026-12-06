# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one neuron whose synapses collect signed
evidence on an internal rhythm and consolidate it competitively, drawing on a single finite
resource pool. Current model: [v2](docs/models/v2/index.md).

## Quick start

```bash
python scripts/dashboard.py     # open the dashboard (builds the site when sources change)
python -m arlu.checks           # property checks of the model (pass or fail)
python -m arlu.experiments      # run the single-unit experiments (NumPy and SciPy, ~2 min)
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

Phase 1 (single unit), model v2 (draft). Six intrinsic parameters; the cell regulates its
firing toward resource equilibrium through windowed, rhythm-signed evidence. See the [v2 baseline](docs/studies/v2-baseline.md). Earlier models are preserved at
git tags `model-v0` and `model-v1`.

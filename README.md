# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one rate neuron whose suppression,
association, and consolidation rates are gated by a single finite resource pool.

## Quick start

```bash
python scripts/dashboard.py     # open the experiment page (builds the site when sources change)
python -m arlu.experiments      # run the single-unit protocol (NumPy only, ~1 min)
python scripts/parity.py        # check the browser port matches the Python model
```

The experiment is a page of the static site, rendered by a sibling
[mndsite](https://github.com/kotulc/mndsite) checkout (set `MNDSITE` if it lives elsewhere).
The first launch, and any launch after editing `docs/`, `site/`, or `configs/`, rebuilds
in about a minute; otherwise it opens immediately. Use `--build` to force a rebuild.

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | Python reference model, stimuli, simulation, experiments |
| [configs/default.json](configs/default.json) | Default parameters shared by Python and the dashboard |
| [site/components/](site/components/) | Browser port of the model and the experiment page |
| [scripts/dashboard.py](scripts/dashboard.py) | Build if needed, serve, and open the experiment page |
| [scripts/parity.py](scripts/parity.py) | Python vs browser agreement check |
| [docs/](docs/) | Site content (below) |

## Documentation

| Page | Contents |
|---|---|
| [Introduction](docs/introduction.md) | Overview, key concepts, definitions |
| [Experiment](docs/experiment.mdx) | Run protocols on the neuron; presets reproduce findings |
| [Guide](docs/guide.md) | How the framework fits together, inspecting runs, making changes |
| [Model](docs/model.md) | Equations, defaults, assumptions |
| [Findings](docs/findings/) | Dated experiment results, failure modes, open questions |
| [Concept](docs/concept/index.md) | Research hypothesis, plasticity model, roadmap, background |

## Status

Phase 1 (single unit), first iteration. Habituation, recovery, and spacing effects
emerge; weight growth is unbounded and suppression can run away at high plasticity cost.
See the [initial characterization](docs/findings/initial-characterization.md).

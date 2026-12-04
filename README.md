# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one rate neuron whose suppression,
association, and consolidation rates are gated by a single finite resource pool.

## Quick start

```bash
python scripts/dashboard.py     # open the dashboard (builds the site when sources change)
python -m arlu.experiments      # run the single-unit protocol (NumPy only, ~1 min)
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
| [arlu/](arlu/) | Python reference model, stimuli, simulation, experiments |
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
| [Guide](docs/framework/guide.md) | How the framework fits together, inspecting runs, making changes |
| [Model](docs/framework/model.md) | Equations, defaults, assumptions |
| [Studies](docs/studies/) | Dated experiment results, failure modes, open questions |
| [Background](docs/background/index.md) | Research hypothesis, plasticity model, roadmap |

## Status

Phase 1 (single unit), first iteration. Habituation, recovery, and spacing effects
emerge; weight growth is unbounded and suppression can run away at high plasticity cost.
See the [initial characterization](docs/studies/initial-characterization.md).

# model-arlu

A minimal Adaptive Regulatory Learning Unit (ARLU): one rate neuron whose suppression,
association, and consolidation rates are gated by a single finite resource pool.

## Quick start

```bash
python -m arlu.experiments      # run the single-unit protocol (NumPy only, ~1 min)
python scripts/parity.py        # check the browser port matches the Python model
```

Build the dashboard site from a sibling [mndsite](https://github.com/kotulc/mndsite) checkout:

```bash
cd ../mndsite
node scripts/cli.js build --config ../model-arlu/mndsite.yaml
python -m http.server 8765 --directory ../model-arlu/dist   # open /neuron/
```

## Layout

| Path | Purpose |
|---|---|
| [arlu/](arlu/) | Python reference model, stimuli, simulation, experiments |
| [configs/default.json](configs/default.json) | Default parameters shared by Python and the dashboard |
| [site/components/](site/components/) | Browser port of the model and the live dashboard |
| [scripts/parity.py](scripts/parity.py) | Python vs browser agreement check |
| [docs/](docs/) | Site content (below) |

## Documentation

| Page | Contents |
|---|---|
| [Neuron](docs/neuron.mdx) | Live dashboard and things to try |
| [Guide](docs/guide.md) | How the framework fits together, inspecting runs, making changes |
| [Model](docs/model.md) | Equations, defaults, assumptions |
| [Findings](docs/findings/) | Dated experiment results, failure modes, open questions |
| [Concept](docs/concept/index.md) | Research hypothesis, plasticity model, roadmap, background |

## Status

Phase 1 (single unit), first iteration. Habituation, recovery, and spacing effects
emerge; weight growth is unbounded and suppression can run away at high plasticity cost.
See the [initial characterization](docs/findings/initial-characterization.md).

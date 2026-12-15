---
title: Guide
description: "Run the experiments, find the code, record a study, set up the GPU, and build the site."
---

# Guide

## Run [#run]

From the repository root. Runs use up to 10 workers at low priority. Circuits need `numba`.

| Command | Runs |
|---|---|
| `python scripts/prune.py puzzles` | Circuits on twelve puzzles (also: `catch`, `change`) |
| `python scripts/rules.py puzzles` | What each rule of a circuit adds (also: `random`, `catch`) |
| `python scripts/life.py` | Populations that keep and read what worked, about 3 minutes |
| `python scripts/skills.py tower` | Skills stacked six levels deep (also: `kits`) |
| `python scripts/questions.py own` | Populations that share answers (also: `given`) |
| `python scripts/recipe.py puzzles` | The circuit module with one recipe (also: `life`, `questions`, `joint`, `catch`) |
| `python scripts/act.py` | The same module acting in 14 tiny worlds, about 20 minutes |
| `python scripts/suite.py` | The planning agent on four games |
| `python scripts/ablate.py` | The agent with parts removed |
| `python scripts/dashboard.py` | Builds the site if needed and opens the cell dashboard |
| `python scripts/parity.py` | Checks the browser and GPU copies of the models against the originals (needs Node) |
| `python -m pytest` | Tests |

## Code map [#map]

| Level | Code | Experiments |
|---|---|---|
| Cell | `arlu/layer.py`, `arlu/estimator.py` | `scripts/world.py`, `nonlinear.py`, `layer_bench.py` |
| Circuit | `arlu/circuit.py`, `arlu/grid.py` (GPU), `arlu/stack.py` | `scripts/rules.py`, `crowd.py`, `fast.py`, `circuits.py`, `memory.py`, `grow.py`, `depth.py` |
| Population | `arlu/circuit.py`, `arlu/bank.py`, `arlu/routed.py` | `scripts/recipe.py`, `life.py`, `skills.py`, `questions.py`, `problems.py`, `prune.py`, `library.py`, `returning.py`, `recruit.py`, `local_pools.py`, `template.py`, `combined.py` |
| Agent | `arlu/agent.py` | `scripts/act.py`, `actors.py`, `worlds.py`, `envs.py`, `suite.py`, `limits.py`, `ablate.py` |
| Site | `site/components/`, `mndsite.yaml` | `scripts/dashboard.py`, `parity.py` |

Single-neuron code (`arlu/model.py`, `simulate.py`, `population.py`, and others) still runs the
[v3 dashboards](/archive/dashboards); its [user guide](/archive/framework/user-guide) is in the archive.

## Record a study [#recording]

| Step | Detail |
|---|---|
| Name the principle | Before running: what is tested, what we learn if yes, what if no |
| Screen first | About 5 minutes on one problem; run everything only for winners |
| Confirm | On seeds not used for choosing; a simplification against the earlier version on the **same** seeds |
| Save | `results/<study>/*.json`, written as runs finish |
| Write | `docs/studies/<level>/<name>.md` with `date`, `level`, `tags`; sections Summary, Results, Limits, Reproduce |
| Link | Add it to the [list of studies](/studies) and to its level's page |
| Update | [Decisions](/models#decisions) and [ideas](/ideas), if it changes them |
| Reflect | General insights, where they fit in the model, and which principle to study next ([example](/studies/population/module#insights)) |

`level` is Cell, Circuit, Population, or Agent, and may be a list; the folder is the main one. Archived studies name a `model`
version instead.

## GPU [#gpu]

`arlu/population.py` picks a ROCm or CUDA GPU, DirectML, or the CPU. GPU builds of torch live in their own
environment:

| Step | Command (AMD RX 9000 on Windows, gfx1200) |
|---|---|
| Environment | `py -3.13 -m venv %USERPROFILE%\.venvs\arlu-rocm` |
| Torch for ROCm | `python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "torch[device-gfx1200]==2.15.0+rocm10.2.0" numpy scipy` |
| Check | `python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"` |
| Circuits | `python -m pip install numba`, then run `scripts/recipe.py catch` with this environment's Python |

On frames, circuits run on the GPU through `arlu/grid.py`; on plain inputs the CPU (numba) is fast enough. `MIOPEN_LOG_LEVEL=1`
silences the warnings of AMD's library.

## Site [#site]

| Command | Does |
|---|---|
| `python scripts/dashboard.py --build` | Forces a rebuild |
| `npx github:kotulc/mndsite#v0.5.0 dev` | Live server that rebuilds on edits |

| Folder | Holds |
|---|---|
| `docs/models/` | One page per level; edit in place |
| `docs/studies/<level>/` | Studies behind the current model, in a folder per level |
| `docs/ideas.md` | What to reconsider, what is closed |
| `docs/archive/` | Superseded pages, with their original content |

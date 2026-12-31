---
title: Guide
description: "Run the experiments, find the code, record a study, set up the GPU, and build the site."
---

# Guide

## Run [#run]

From the repository root. Runs use up to 10 workers at low priority. Circuits need `numba`.

| Command | Runs |
|---|---|
| `python scripts/unit.py --steps 900` | The unit on moving shapes, about 2 minutes on a GPU |
| `python scripts/riddles.py --puzzles majority` | The unit on puzzles (all 14 without the option) |
| `python scripts/core.py` | The minimal core in all 14 tiny worlds, about 15 seconds ([study](/studies/agent/core)); `--in catch chase` for pixel games |
| `python scripts/live.py` | [The mind](/models/mind) in 14 tiny worlds and 5 small games, about a minute; `--in deep` for three that need depth |
| `python scripts/answer.py` | The mind on twelve puzzles, about 5 minutes for `--seeds 6` |
| `python scripts/answer_cells.py --bigger 8 12` | Cells that solve mazes together, sharing one mind, about a minute |
| `python scripts/live.py --in Pong --steps 99400` | The mind on Atari, 1 to 8 minutes a game; `--in atari` for all 26. Needs `pip install ale-py` |
| `python scripts/unit_acts.py` | The unit acting in four tiny worlds, about 3 minutes |
| `python scripts/rewards.py` | Reward as a forecast in three tiny worlds, 1 to 2 minutes on a CPU ([study](/studies/cell/reward)) |
| `python scripts/one_run.py` | Two ways growth can judge a part, with one run; seconds on a CPU, no packages needed |
| `python scripts/baseline.py --quick` | What a change breaks, about 1.5 minutes |
| `python scripts/baseline.py --name N` | Every score of the unit, 21 saved runs, about 13 minutes on an M4 laptop; `--list` shows what is left, `--against fast` compares with the last full check |
| `python scripts/theory.py` | The checks behind [theory](/theory), seconds |
| `python scripts/grow_check.py` | Growth from one run, about 10 minutes on a CPU; copies kept and when |
| `python scripts/suite.py` | The earlier scene model on twelve domains, about 5 minutes on a GPU (`--name N -- <options>` saves the scores) |
| `python scripts/sound.py mlp` | Baselines on spoken digits (also: `gru`, `logistic`); needs `python -I scripts/fsdd.py` once |
| `python scripts/reader.py sound` | Questions answered from what the earlier scene model sees and recognizes (also: `digits`, `cora`) |
| `python scripts/match.py chain` | Lookups in several steps, seconds on a CPU (also `noisy`, `cora`) |
| `python scripts/survey.py` | Which part a unit needs for which problem ([study](/studies/cell/survey)) |
| `python scripts/prune.py puzzles` | Circuits on twelve puzzles (also: `catch`, `change`) |
| `python scripts/rules.py puzzles` | What each rule of a circuit adds (also: `random`, `catch`) |
| `python scripts/life.py` | Populations that keep and read what worked, about 3 minutes |
| `python scripts/skills.py tower` | Skills stacked six levels deep (also: `kits`) |
| `python scripts/questions.py own` | Populations that share answers (also: `given`) |
| `python scripts/recipe.py puzzles` | The circuit module with one recipe (also: `life`, `questions`, `joint`, `catch`) |
| `python scripts/act.py` | The same module acting in 14 tiny worlds, about 20 minutes |
| `python scripts/dashboard.py` | Builds the site if needed and opens the cell dashboard |
| `python scripts/parity.py` | Checks the browser and GPU copies of the models against the originals (needs Node) |
| `python -m pytest tests` | Tests |

## Code map [#map]

| Level | Code | Experiments |
|---|---|---|
| The mind (current, acting) | `scripts/mind.py`, `adapters.py` | `live.py`, `answer.py` (puzzles), `answer_cells.py` (mazes); worlds: `worlds.py`, `games.py`, `atari.py` |
| The unit (current) | `scripts/unit.py` | `riddles.py` (14 puzzles), `rewards.py` (values), `one_run.py` (growth) |
| Earlier: scenes on any graph | `scripts/flow.py`, `codes.py`, `reader.py`, `match.py` | `scripts/suite.py`; one script per domain: `scenes.py`, `graphs.py`, `video.py`, `digits.py`, `cora.py`, `streams.py`, `sound.py`; `survey.py`, `spares.py`, `ask.py`, `foresee.py`, `depth.py`, `noisy.py` |
| Earlier: ball worlds | `arlu/balls.py` | `scripts/medium.py` (ball, signal, paddle); earlier grid stages `grid.py`, `local.py`, `pair.py`, `push.py`, `memory.py` |
| Cell | `arlu/circuit.py` | `scripts/rules.py` |
| Circuit | `arlu/circuit.py`, `arlu/grid.py` (GPU) | `scripts/rules.py`, `crowd.py`, `fast.py`, `puzzles.py` |
| Population | `arlu/circuit.py` | `scripts/recipe.py`, `life.py`, `skills.py`, `questions.py`, `problems.py`, `prune.py`, `library.py`, `returning.py` |
| Agent | `arlu/circuit.py` | `scripts/act.py`, `actors.py`, `worlds.py`, `envs.py` |
| Shared | | `scripts/runs.py` (paths, priority) |
| Site | `site/components/`, `mndsite.yaml` | `scripts/dashboard.py`, `parity.py` |

Single-neuron code (`arlu/model.py`, `simulate.py`, `population.py`, and others) still runs the
[v3 dashboards](/archive/dashboards); its [user guide](/archive/framework/user-guide) is in the archive.
The pools' cell and the planning agent built on it are in `archive/` as they last ran, not maintained.

## Record a study [#recording]

| Step | Detail |
|---|---|
| Name the principle | Before running: what is tested, what we learn if yes, what if no |
| Score without the truth | Truth only while learning. Score fresh tests run freely: from an empty memory, with the model's own answers where it learned from truths. Online scores only where the truth is something the model would see anyway (the next frame, a reward) |
| Screen first | About 5 minutes on one problem; run everything only for winners |
| Confirm | On seeds not used for choosing; a simplification against the earlier version on the **same** seeds |
| Save | `results/<study>/*.json`, written as runs finish |
| Write | `docs/studies/<level>/<name>.md` with `date`, `level`, `tags`; sections Summary, Results, Limits, Reproduce |
| Link | Add it to the [list of studies](/studies) and to its level's page |
| Update | [Decisions](/models#decisions) and [ideas](/archive/ideas), if it changes them |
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

### Apple GPUs [#apple]

Plain `pip install torch` is enough. Start long runs with `caffeinate -s -i`, so the Mac doesn't sleep. Measured on an M4 with torch 2.16:

| What is slow | Instead |
|---|---|
| `@` and `bmm` become up to 40 times slower once a program has used more than about 14 shapes | `flow.times`, the same product through `baddbmm` |
| `x.T @ d` with few columns in `d`: up to 7 times slower | `(d.T @ x).T` |
| Arrays beyond about 400 MB | Portions (`--batch`) |
| Small graphs | The CPU, one thread per run: as fast for puzzles (mazes 2.5 times slower), and the GPU stays free for scenes |

## Site [#site]

| Command | Does |
|---|---|
| `python scripts/dashboard.py --build` | Forces a rebuild |
| `npx github:kotulc/mndsite#v0.5.0 dev` | Live server that rebuilds on edits |
| `npx github:kotulc/mndsite#v0.5.0 build --output /tmp/site` | The same build GitHub runs on every push, in seconds. Run it before pushing docs: one bad tag stops the whole site |

| Folder | Holds |
|---|---|
| `docs/models/` | One page per level; edit in place |
| `docs/studies/<level>/` | Studies behind the current model, in a folder per level |
| `docs/archive/ideas.md` | What to reconsider, what is closed |
| `docs/archive/` | Superseded pages, with their original content |

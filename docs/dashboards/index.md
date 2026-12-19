---
title: Dashboards
description: "Interactive views, one per level: cell, circuit, and population. They run the models live in the browser."
---

# Dashboards

| Level | Dashboard | Shows |
|---|---|---|
| Cell | [Medium](/dashboards/medium) | Replays of the adaptive medium: activity by tag, any cell's links |
| Cell | [Grid](/dashboards/grid) | Replays of the grid study: input, target, estimate, surprise per horizon |
| Cell | [Cell](/dashboards/cell) | One cell learning targets: estimate, error, surprise, weights |
| Circuit | [Circuit](/dashboards/circuit) | One random circuit solving puzzles: wiring, outputs, memory |
| Population | [Population](/dashboards/population) | Many circuits side by side: errors, who answers, who is dropped or recruited |

| Shared | |
|---|---|
| Layout | What to run on top, then playback, a figure with state and parameters beside it, and experiment cards |
| Cards | Load a run; each states a result measured with the same code |
| Code | Browser copies of the Python models, checked by `scripts/parity.py` |

Not shown yet: circuits that act (tiny worlds) and the game of catch. The dashboards of the last single-neuron
model, v3, are in the [archive](/archive/dashboards).

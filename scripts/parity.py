"""Check that the browser port (site/components/arlu.js) matches the Python model.

Usage: python scripts/parity.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import stimuli  # noqa: E402
from arlu.model import Params  # noqa: E402
from arlu.simulate import run  # noqa: E402


JS = (ROOT / "site" / "components" / "arlu.js").as_uri()
NODE = """
import { DEFAULTS, rest, step, stimulus } from '%s'
const [pattern, T, dt] = process.argv.slice(1)
const input = stimulus({ pattern, duration: 2, period: 10, amplitude: 1 })
const s = rest(100, DEFAULTS), R = [], y = []
for (let k = 0; k < Math.round(T / dt); k++) {
  R.push(s.R); y.push(s.y); step(s, input(k * dt), DEFAULTS, +dt)
}
console.log(JSON.stringify({ DEFAULTS, R, y, w: Array.from(s.w) }))
""" % JS


def js_run(pattern, T, dt):
    """Run the browser model under Node and return its JSON output."""
    out = subprocess.run(["node", "--input-type=module", "-e", NODE, pattern, str(T), str(dt)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    """Compare defaults and trajectories for each deterministic pattern."""
    P, T, dt, ok = Params.load(), 120, 0.01, True

    for pattern in ("off", "flash", "loom", "bar", "dot"):
        js = js_run(pattern, T, dt)
        py = run(P, stimuli.train(pattern, T, dt), dt)

        err = max(np.abs(py["R"] - js["R"]).max(), np.abs(py["y"] - js["y"]).max(),
            np.abs(py["final"].w - js["w"]).max())
        ok &= err < 1e-9
        print(f"{pattern:6s} max |py - js| = {err:.2e}")

    same = js["DEFAULTS"] == P.to_dict()
    ok &= same
    print(f"defaults match configs/default.json: {same}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

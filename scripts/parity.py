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
import { DEFAULTS, simulate } from '%s'
const r = simulate(DEFAULTS, JSON.parse(process.argv[1]))
const last = Array.from(r.w.subarray((r.n - 1) * 100))
console.log(JSON.stringify({ DEFAULTS, stride: r.stride, R: Array.from(r.R),
  y: Array.from(r.y), w: last }))
""" % JS

# Deterministic protocols; noise uses different random generators on each side
BLOCK = {"duration": 2.0, "period": 10.0, "amplitude": 1.0}
PROTOCOLS = {p: [{"pattern": p, "length": 120, **BLOCK}]
    for p in ("off", "flash", "loom", "bar", "dot")}
PROTOCOLS["cycle"] = [{"pattern": "cycle", "length": 40, **BLOCK}]  # stops before noise
PROTOCOLS["recovery"] = [{"pattern": "flash", "length": 200, **BLOCK},
    {"pattern": "off", "length": 200, **BLOCK}, {"pattern": "flash", "length": 100, **BLOCK}]


def js_run(blocks):
    """Run the browser protocol runner under Node and return its JSON output."""
    out = subprocess.run(["node", "--input-type=module", "-e", NODE, json.dumps(blocks)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    """Compare defaults and sampled trajectories for each protocol."""
    P, dt, ok = Params.load(), 0.01, True

    for name, blocks in PROTOCOLS.items():
        js = js_run(blocks)
        py = run(P, stimuli.protocol(blocks, dt), dt, every=js["stride"])

        err = max(np.abs(py["R"] - js["R"]).max(), np.abs(py["y"] - js["y"]).max(),
            np.abs(py["w"][-1] - js["w"]).max())
        ok &= err < 1e-6  # browser stores per-synapse state as float32
        print(f"{name:9s} max |py - js| = {err:.2e}")

    same = js["DEFAULTS"] == P.to_dict()
    ok &= same
    print(f"defaults match configs/default.json: {same}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

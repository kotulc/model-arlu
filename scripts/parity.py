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
import { DEFAULTS, SETTINGS, simulate } from '%s'
const P = { ...DEFAULTS, ...JSON.parse(process.argv[2]) }
const r = simulate(P, JSON.parse(process.argv[1]), { w0: 0.5, spread: 0 })
const last = k => Array.from(r[k].subarray((r.n - 1) * 100))
console.log(JSON.stringify({ DEFAULTS, SETTINGS, stride: r.stride, R: Array.from(r.R),
  v: Array.from(r.v), y: Array.from(r.y), d: Array.from(r.d), w: last('w'),
  u: last('u') }))
""" % JS

# Deterministic protocols; noise uses different random generators on each side
BLOCK = {"duration": 2.0, "period": 10.0, "amplitude": 1.0}
PROTOCOLS = {p: [{"pattern": p, "length": 300, **BLOCK}]
    for p in ("off", "flash", "top", "loom", "bar", "dot")}
PROTOCOLS["cycle"] = [{"pattern": "cycle", "length": 40, **BLOCK}]  # stops before noise
PROTOCOLS["contradiction"] = [{"pattern": "flash", "length": 200, **BLOCK, "onset": 1.5},
    {"pattern": "flash", "length": 200, **BLOCK, "onset": 6.5},
    {"pattern": "off", "length": 100, **BLOCK}]
CELLS = {"default": {}, "pacemaker": {"b": 1.1}}  # parameter overrides


def js_run(blocks, overrides):
    """Run the browser protocol runner under Node and return its JSON output."""
    args = [json.dumps(blocks), json.dumps(overrides)]
    out = subprocess.run(["node", "--input-type=module", "-e", NODE, *args],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    """Compare defaults and sampled trajectories for each cell and protocol."""
    ok = True

    for cell, overrides in CELLS.items():
        P = Params.load(**overrides)
        for name, blocks in PROTOCOLS.items():
            js = js_run(blocks, overrides)
            h = js["SETTINGS"]["h"]
            py = run(P, stimuli.protocol(blocks, h), h, every=js["stride"], w0=0.5, spread=0.0)

            # Random starts use different generators, so both sides start from w0 = 0.5
            err = max(max(np.abs(py[k] - js[k]).max() for k in ("R", "v", "y", "d")),
                max(np.abs(py[k][-1] - js[k]).max() for k in ("w", "u")))
            ok &= err < 1e-6  # browser stores per-synapse state as float32
            print(f"{cell:9s} {name:13s} max |py - js| = {err:.2e}")

    same = js["DEFAULTS"] == Params.load().to_dict()
    ok &= same
    print(f"defaults match configs/default.json: {same}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

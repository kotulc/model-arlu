"""Shared settings for experiment runs: where results go, input noise, and low-priority workers."""
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "agent"  # results of acting
SIGMA = 0.1  # noise on inputs
sys.path.insert(0, str(ROOT))  # so that scripts can import arlu


def lower_priority():
    """Run a worker below normal priority, so interactive programs stay responsive."""
    if sys.platform == "win32":
        import ctypes
        BELOW_NORMAL = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),
            BELOW_NORMAL)
    else:
        os.nice(10)

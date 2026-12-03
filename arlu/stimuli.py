"""Pixel-grid visual stimuli loosely modeled on larval zebrafish assays.

Each pixel drives one synapse. A stimulus is a pattern shown for `duration`
seconds once every `period` seconds, scaled by `amplitude`, on a dark background.
"""
import numpy as np


PATTERNS = ("off", "flash", "loom", "bar", "dot", "noise")
SIDE = 10          # grid side length in pixels
NOISE_FRAME = 0.1  # seconds between noise refreshes


def frame(pattern, phase, side=SIDE, rng=None):
    """Return one (side, side) frame of `pattern` at `phase` in [0, 1) of its on-time."""
    c = np.arange(side) + 0.5
    col, row = np.meshgrid(c, c)

    if pattern == "flash":  # whole-field flash
        return np.ones((side, side))

    if pattern == "loom":  # disk expanding toward collision, r ~ 1 / (t_c - t)
        r = 0.5 / (1 - 0.95 * phase)
        return (np.hypot(col - side / 2, row - side / 2) < r).astype(float)

    if pattern == "bar":  # vertical bar, two pixels wide, sweeping left to right
        x = phase * (side + 2) - 1
        return (np.abs(col - x) < 1).astype(float)

    if pattern == "dot":  # small prey-like dot orbiting in the upper-left quadrant
        a = 2 * np.pi * phase
        cx, cy = side * (0.3 + 0.12 * np.cos(a)), side * (0.3 + 0.12 * np.sin(a))
        return (np.hypot(col - cx, row - cy) < 0.9).astype(float)

    if pattern == "noise":  # sparse random pixels
        return (rng.random((side, side)) < 0.2).astype(float)

    return np.zeros((side, side))


def phase_at(t, duration, period, onset=0.0):
    """Phase in [0, 1) within the current presentation, or None between presentations."""
    s = t - onset
    if s < 0 or s % period >= duration:
        return None
    return (s % period) / duration


def train(pattern, T, dt, side=SIDE, duration=2.0, period=10.0, amplitude=1.0, onset=0.0,
        seed=0):
    """Return a (steps, side*side) input array for a repeated stimulus."""
    rng = np.random.default_rng(seed)
    steps = int(round(T / dt))
    X = np.zeros((steps, side * side))
    noise, last = None, -np.inf

    for k in range(steps):
        t = k * dt
        phase = phase_at(t, duration, period, onset)
        if phase is None:
            continue

        # Noise refreshes on its own clock so it is independent of dt
        if pattern == "noise":
            if t - last >= NOISE_FRAME - 1e-9:
                noise, last = frame("noise", phase, side, rng), t
            X[k] = amplitude * noise.ravel()
        else:
            X[k] = amplitude * frame(pattern, phase, side).ravel()

    return X


def concat(*blocks):
    """Join input arrays in time, e.g. stimulation then rest then recall."""
    return np.concatenate(blocks, axis=0)

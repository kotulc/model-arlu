"""Spoken digits (Free Spoken Digit Dataset, v1.0.10) as frequency bands over time.
Reads the recordings straight from downloads/fsdd/fsdd.zip and saves downloads/fsdd/bands.npz: x (clips, STEPS,
BANDS) in 0..1, the loudness of each band every 16 ms (the top 40 dB of a clip; silence after its end); label; and
test, the first 5 recordings of every speaker and digit, as the data set defines it.
Usage: python -I scripts/fsdd.py"""
import io
import re
import wave
import zipfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "downloads" / "fsdd"
RATE, HOP, WINDOW, STEPS, BANDS, LOW = 8000, 128, 256, 48, 32, 100  # Hz, samples, samples, frames, bands, Hz


def filters(size=512):
    """Triangular filters (BANDS, size / 2 + 1), evenly spaced on the mel scale from LOW to half the rate."""
    mel, hertz = lambda f: 2595 * np.log10(1 + f / 700), lambda m: 700 * (10 ** (m / 2595) - 1)
    edge = hertz(np.linspace(mel(LOW), mel(RATE / 2), BANDS + 2))
    f = np.arange(size // 2 + 1) * RATE / size
    up, down = (f - edge[:-2, None]) / np.diff(edge)[:-1, None], (edge[2:, None] - f) / np.diff(edge)[1:, None]
    return np.minimum(up, down).clip(0)


def bands(sound, mel):
    """One clip (samples) as loudness per step and band."""
    sound = np.pad(sound, (0, max(0, STEPS * HOP + WINDOW - len(sound))))
    frames = np.stack([sound[t * HOP:t * HOP + WINDOW] for t in range(STEPS)]) * np.hanning(WINDOW)
    power = (np.abs(np.fft.rfft(frames, 512)) ** 2) @ mel.T
    return (1 + np.log10(power / power.max() + 1e-12) / 4).clip(0, 1)


def main():
    clips, label, test, mel = [], [], [], filters()
    with zipfile.ZipFile(DATA / "fsdd.zip") as z:
        for name in sorted(z.namelist()):
            if not (m := re.search(r"/recordings/(\d)_([a-z]+)_(\d+)\.wav$", name)):
                continue
            with wave.open(io.BytesIO(z.read(name))) as w:
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2), name
                clips.append(bands(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float), mel))
            label.append(int(m[1]))
            test.append(int(m[3]) < 5)
    np.savez_compressed(DATA / "bands.npz", x=np.array(clips, np.float32), label=np.array(label), test=np.array(test))
    print(f"{len(clips)} clips, {sum(test)} for testing, mean loudness {np.mean(clips):.2f}")


if __name__ == "__main__":
    main()

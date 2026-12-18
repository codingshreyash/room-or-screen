"""Measure four bands on each decoded mix, aligned with cached ASR frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from time import monotonic

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

from .audio import CACHE, LENGTH, stimuli
from .channels import channel
from .fusion_eval import records
from .separate_eval import SETS

OUT = CACHE / "frequency"
EDGES = (300, 700, 1300, 2100, 3400)
HOP = 8 * 160
STEPS = LENGTH // HOP + 1
WINDOW = hann(HOP, sym=False)
BINS = np.searchsorted(np.fft.rfftfreq(HOP, 1 / 16000), EDGES)


def band_file(split, path):
    return OUT / f"{split}_{path}.npy"


def bands(x):
    """Root summed power per time and band. Neither labels nor pairs are inputs."""
    if x.ndim != 2 or x.shape[1] != LENGTH:
        raise ValueError("Expected a batch of two-second telephone mixes")
    padded = np.pad(x, ((0, 0), (HOP // 2, HOP // 2)), mode="reflect")
    frames = padded.reshape(len(x), STEPS, HOP)
    power = np.abs(rfft(frames * WINDOW.astype(x.dtype, copy=False), axis=-1)) ** 2
    return np.sqrt(
        np.stack(
            [
                power[..., lo:hi].sum(-1)
                for lo, hi in zip(BINS[:-1], BINS[1:], strict=True)
            ],
            axis=-1,
        )
    )


def load_bands(split, path):
    x = np.load(band_file(split, path), allow_pickle=False)
    n = 2160 if split == "train" else len(records(split)) * 34
    if x.shape != (n, STEPS, 4) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError(f"Invalid band inputs for {split} {path}")
    return x


def extract(split, path):
    dest = band_file(split, path)
    if dest.exists():
        load_bands(split, path)
        return
    start = monotonic()
    batches = []
    with ThreadPoolExecutor(4) as pool:
        convert = partial(channel, mode=path)
        for block in batched(stimuli(split), 64):
            x = np.stack(list(pool.map(convert, block)))
            batches.append(bands(x))
    values = np.concatenate(batches)
    n = 2160 if split == "train" else len(records(split)) * 34
    assert values.shape == (n, STEPS, 4) and np.isfinite(values).all()
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, values)
    tmp.replace(dest)
    print(split, path, n, "clips", round(monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=("mulaw", "amr"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for path in [args.path] if args.path else ("mulaw", "amr"):
        if path == "mulaw":
            extract("train", path)
        for split, paths in SETS.items():
            if path in paths:
                extract(split, path)

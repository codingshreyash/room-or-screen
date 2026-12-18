"""Extract only valid ASR frames. Check their moments against earlier runs."""
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from time import monotonic

import numpy as np
import torch

from .audio import CACHE, EXTRA_SETS, stimuli
from .channels import channel
from .features import Encoder
from .fusion_inputs import verify_inputs
from .fusion_train import LAYERS
from .separate_eval import SETS

OUT = CACHE / "temporal"
DIM = len(LAYERS) * 1024


def frame_file(split, path):
    return OUT / f"{split}_{path}.npy"


def encoded_batches(split, path, size):
    # Overlap the CPU work for the next clips with the encoder on the GPU.
    with ThreadPoolExecutor(4) as pool:
        encode = partial(channel, mode=path)
        for block in batched(stimuli(split), size * 3):
            yield from batched(pool.map(encode, block), size)


def batches(split, path, size):
    it = encoded_batches(split, path, size)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(next, it, None)
        while (batch := pending.result()) is not None:
            pending = pool.submit(next, it, None)
            yield batch


def moments(frames):
    h = frames.reshape(*frames.shape[:2], len(LAYERS), 1024)
    return np.concatenate([h.mean(1), h.std(1)], axis=-1)


def extract(enc, split, path, size=24):
    start = monotonic()
    dest = frame_file(split, path)
    count = (
        2160
        if split == "train"
        else (320 if split == "check" else EXTRA_SETS[split]) * 34
    )
    old = CACHE / ("fusion" if split in EXTRA_SETS else "layers") / dest.name
    prior = np.load(old, mmap_mode="r") if old.exists() else None
    error = 0.0
    done = 0
    tmp = dest.with_suffix(".partial")
    for batch in batches(split, path, size):
        frames = enc(batch, frame_layers=LAYERS)
        if not done:
            print(split, path, frames.shape, flush=True)
            assert frames.shape[2] == DIM
            result = np.lib.format.open_memmap(
                tmp, mode="w+", dtype="f4", shape=(count, *frames.shape[1:])
            )
        end = done + len(batch)
        result[done:end] = frames
        if prior is not None:
            target = np.stack([prior[k - 1, done:end] for k in LAYERS], axis=1)
            diff = moments(frames) - target
            error = max(error, float(np.sqrt(np.sum(diff**2) / np.sum(target**2))))
            if error > 1e-4:
                raise ValueError(
                    f"Frame summaries disagree for {split} {path}: {error}"
                )
        done = end
        if done % (size * 40) == 0 or done == count:
            print(split, path, done, count, round(monotonic() - start, 1), flush=True)
    assert done == count
    result.flush()
    del result
    tmp.replace(dest)
    print(
        "complete",
        split,
        path,
        "max relative batch error",
        error if prior is not None else "no prior",
        flush=True,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [("train", "mulaw")] + [
        (s, c) for c in ("mulaw", "amr") for s, paths in SETS.items() if c in paths
    ]
    if sys.argv[1:]:
        jobs = [(s, c) for s, c in jobs if s in sys.argv[1:]]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = None
    for split, path in jobs:
        if frame_file(split, path).exists():
            continue
        if enc is None:
            print("Encoder", device, flush=True)
            enc = Encoder(device, all_layers=True, depth=max(LAYERS))
        if split in EXTRA_SETS and path == "mulaw":
            verify_inputs(split)
        extract(enc, split, path)
        if device == "mps":
            torch.mps.empty_cache()

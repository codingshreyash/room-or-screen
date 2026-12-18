"""One forward pass for all requested layers. Store each layer contiguously for fitting."""
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched

import numpy as np
import torch

from .audio import CACHE, EXTRA_SETS, LENGTH, stimuli
from .channels import channel
from .features import Encoder


def extract(encoder, split, paths, size):
    output = CACHE / ("fusion" if split in EXTRA_SETS else "layers")
    assert encoder.depth == (7 if split in EXTRA_SETS else 24)
    output.mkdir(exist_ok=True)
    paths = [path for path in paths if not (output / f"{split}_{path}.npy").exists()]
    if not paths:
        return
    count = {
        "train": 2160,
        "test": 2720,
        "fresh": 2040,
        "check": 10880,
        **{name: size * 34 for name, size in EXTRA_SETS.items()},
    }[split]
    # The largest split would otherwise keep 1.4 GB of audio in RAM throughout.
    with tempfile.TemporaryFile(dir=output) as work:
        raw = np.memmap(work, mode="w+", dtype="f4", shape=(count, LENGTH))
    for i, wave in enumerate(stimuli(split), 1):
        raw[i - 1] = wave
    assert i == count
    for path in paths:
        t = time.monotonic()
        dest = output / f"{split}_{path}.npy"
        tmp = dest.with_suffix(".partial")
        features = np.lib.format.open_memmap(
            tmp, mode="w+", dtype="f4", shape=(encoder.depth, count, 2048)
        )
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for block in batched(raw, size * 8):
                for batch in batched(
                    pool.map(partial(channel, mode=path), block), size
                ):
                    features[:, done : done + len(batch)] = encoder(batch)
                    done += len(batch)
                print(
                    split, path, done, count, round(time.monotonic() - t, 1), flush=True
                )
        assert done == count
        reference = CACHE / dest.name
        if reference.exists():
            layer7 = np.load(reference, mmap_mode="r")
            err = np.linalg.norm(features[6] - layer7) / np.linalg.norm(layer7)
            print("layer 7 relative error", float(err), flush=True)
            assert err < 1e-4
        features.flush()
        del features
        tmp.replace(dest)
        print("complete", split, path, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    enc = Encoder(
        "mps" if torch.backends.mps.is_available() else "cpu", all_layers=True
    )
    print(enc.device, flush=True)
    for arg in sys.argv[1:]:
        split, *paths = arg.split(",")
        extract(enc, split, paths, 32)
        if enc.device == "mps":
            torch.mps.empty_cache()

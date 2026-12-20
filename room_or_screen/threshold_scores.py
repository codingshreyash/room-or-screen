"""Score the frozen models on every phone mix, without feeding in sound labels."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .fusion_eval import features
from .hybrid_eval import FREQUENCY, route_clips, score_frames
from .hybrid_verify import native_routes, score_native
from .nonlinear_train import OUT, SEEDS
from .separate_eval import SETS
from .sound_thresholds import DIRECTORY
from .temporal_eval import load_frames


def checkpoints():
    nets = {}
    for name in ("pointwise", "frequency"):
        for seed in SEEDS:
            with np.load(OUT / f"{name}-{seed}.npz") as saved:
                nets[name, seed] = dict(saved)
    first = nets["frequency", SEEDS[0]]
    for seed in SEEDS:
        for k in ("route_weight", "route_bias"):
            np.testing.assert_array_equal(nets["frequency", seed][k], first[k])
    return nets


def batches(nets, *, native):
    for path in ("mulaw", "amr"):
        for split, paths in SETS.items():
            if path not in paths:
                continue
            x = features(split, path)
            frames = load_frames(split, path)
            bands = FREQUENCY.bands(split, path)
            p = nets["frequency", SEEDS[0]]
            if native:
                route = native_routes(x, p)
                scores = score_native(
                    frames, nets, route, None, study=FREQUENCY, bands=bands
                )
            else:
                route = route_clips(x, p)
                scores, _ = score_frames(frames, nets, route, bands)
            yield (
                split,
                path,
                dict(gunshot=route, **{f"{m}_{s}": v for (m, s), v in scores.items()}),
            )


def score():
    with threadpool_limits(limits=1):
        for split, path, values in batches(checkpoints(), native=False):
            tmp = DIRECTORY / f"{split}_{path}.partial"
            with tmp.open("wb") as f:
                np.savez(f, **values)
            tmp.replace(tmp.with_suffix(".npz"))
            print("Scored", split, path, flush=True)


def verify():
    actual = {}
    with ProcessPoolExecutor(1) as pool:
        worker = pool.submit(score)
        for split, path, values in batches(checkpoints(), native=True):
            actual[split, path] = values
            print("Recomputed", split, path, flush=True)
        worker.result()
    for (split, path), values in actual.items():
        with np.load(DIRECTORY / f"{split}_{path}.npz") as saved:
            np.testing.assert_array_equal(saved["gunshot"], values["gunshot"])
            for key in values.keys() - {"gunshot"}:
                np.testing.assert_allclose(
                    saved[key], values[key], rtol=1e-9, atol=1e-9
                )
    print(
        "Verified every score and predicted sound for",
        len(actual),
        "sets and codecs",
        flush=True,
    )


if __name__ == "__main__":
    DIRECTORY.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

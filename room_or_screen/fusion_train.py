"""Pool three layers' features in one fit, or average their three fitted scores."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE
from .channels import TRAIN
from .layer_train import DIRECTORY, checkpoint
from .train import fit_folds

LAYERS = (2, 3, 6)
OUT = CACHE / "fusion"
PATHS = TRAIN + ("band",)
RECIPES = ("mulaw", "mixed", "band", "g722", "opus", "clean")


def combined_features(path):
    x = np.load(DIRECTORY / f"train_{path}.npy", mmap_mode="r")
    return np.concatenate([x[k - 1] for k in LAYERS], axis=-1)


def average_fit(recipe):
    weights, held = [], []
    for k in LAYERS:
        with np.load(checkpoint(recipe, k)) as single:
            weights.append(single["models"])
            held.append(single["validation"])
    slopes = np.concatenate([w[:, :-1] for w in weights], axis=1) / len(weights)
    intercept = np.mean([w[:, -1] for w in weights], axis=0)
    return np.column_stack((slopes, intercept)), np.mean(held, axis=0)


def train_fusion(recipe):
    t = monotonic()
    with threadpool_limits(limits=1):
        paths = PATHS if recipe == "mixed" else (recipe,)
        x = np.stack([combined_features(p) for p in paths])
        joint = fit_folds(recipe, x, c=0.01 / len(LAYERS))
        mean_w, mean_held = average_fit(recipe)
        with np.load(checkpoint(recipe, 7)) as baseline:
            np.testing.assert_array_equal(baseline["paths"], joint["paths"])
            assert (
                joint["validation"].shape
                == mean_held.shape
                == baseline["validation"].shape
            )
        dest = OUT / f"{recipe}.npz"
        with dest.with_suffix(".partial").open("wb") as f:
            np.savez(
                f,
                joint=joint["models"],
                average=mean_w,
                joint_validation=joint["validation"],
                average_validation=mean_held,
            )
        dest.with_suffix(".partial").replace(dest)
    return recipe, round(monotonic() - t, 1)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name, seconds in pool.map(train_fusion, RECIPES):
            print(name, seconds, "seconds", flush=True)

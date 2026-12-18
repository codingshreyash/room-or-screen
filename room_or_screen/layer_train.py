"""Fit the original probes independently on every encoder layer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE
from .channels import TRAIN
from .train import fit_folds

DIRECTORY = CACHE / "layers"
RECIPES = ("mulaw", "clean", "g722", "mixed", "opus", "band")


def checkpoint(recipe, layer):
    return DIRECTORY / f"{recipe}-{layer:02d}.npz"


def fit_layer(task):
    recipe, layer = task
    dest = checkpoint(recipe, layer)
    start = monotonic()
    # The last path contributes only to calibration. The mixed assignment
    # always indexes the first four training paths.
    paths = TRAIN + ("band",) if recipe == "mixed" else (recipe,)
    with threadpool_limits(limits=1):
        features = np.stack(
            [
                np.load(DIRECTORY / f"train_{p}.npy", mmap_mode="r")[layer - 1]
                for p in paths
            ]
        )
        fit = fit_folds(recipe, features)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **fit)
        tmp.replace(dest)
    return f"{recipe} layer {layer:2} {monotonic()-start:.1f}s"


def run(recipes, workers):
    # Fit the layer 7 reference first, then work from shallow to deep.
    layers = [7] + [i for i in range(1, 25) if i != 7]
    tasks = [(r, k) for r in recipes for k in layers if not checkpoint(r, k).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(fit_layer, tasks):
            print(line, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recipes", nargs="*", default=RECIPES)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if not set(args.recipes) <= set(RECIPES):
        cli.error("Unknown recipe")
    run(args.recipes, args.workers)

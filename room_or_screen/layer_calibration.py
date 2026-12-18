"""Match the original clean probe's detection count using training speakers only."""
import numpy as np
from threadpoolctl import threadpool_limits

from .channels import TRAIN
from .layer_train import DIRECTORY, checkpoint
from .train import fit_folds

# The clean and mixed fits do not use the last path to update their coefficients.
PATHS = TRAIN + ("band",)


def training_reference():
    """Score held-out training speakers with clean layer 7 on all calibration paths."""
    features = np.stack(
        [np.load(DIRECTORY / f"train_{p}.npy", mmap_mode="r")[6] for p in PATHS]
    )
    result = fit_folds("clean", features)
    with np.load(checkpoint("clean", 7)) as baseline:
        np.testing.assert_allclose(result["models"], baseline["models"], atol=1e-9)
    return result["validation"]


def threshold(scores, n):
    """Place the cutoff between adjacent replay scores. Never split tied scores."""
    ordered = np.sort(scores.ravel())
    if n < 0 or n > len(ordered):
        raise ValueError(n)
    if n == len(ordered):
        return np.nextafter(ordered[0], -np.inf)
    if n == 0:
        return ordered[-1]
    return (ordered[-n - 1] + ordered[-n]) / 2


def calculate():
    reference = training_reference()
    out = {}
    for path, recipe in (("band", "mixed"), ("mulaw", "mulaw")):
        index = PATHS.index(path)
        targets = (reference[:, index, :, 1:] > 0).sum(axis=(1, 2))
        limits = []
        for layer in range(1, 25):
            with np.load(checkpoint(recipe, layer)) as model:
                held = model["validation"][:, index if recipe == "mixed" else 0, :, 1:]
                # For the mixed fit, the final channel is used only for validation.
                if recipe == "mixed":
                    assert model["paths"].max() < len(TRAIN)
            cut = np.array(
                [threshold(x, n) for x, n in zip(held, targets, strict=True)]
            )
            assert np.array_equal((held > cut[:, None, None]).sum(axis=(1, 2)), targets)
            limits.append(cut)
        out[path] = limits
        out[path + "_target"] = targets
    np.savez(DIRECTORY / "training_cutoffs.npz", **out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        calculate()

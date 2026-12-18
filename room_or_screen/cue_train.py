"""Remove directions of change learned from background swaps on training audio."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .contrastive_train import contrastive
from .cue_inputs import OUT
from .fusion_train import LAYERS, combined_features
from .nonlinear_train import OUT as FITS
from .nonlinear_train import SEEDS, run

REMOVALS = {"remove32": 32, "remove_all": None}


def differences():
    swapped = np.load(OUT / "swapped.npy")
    original = combined_features("mulaw").reshape(360, 6, -1)[:, 0]
    return torch.from_numpy(
        original - np.concatenate([swapped[k - 1] for k in LAYERS], axis=1)
    )


def basis(d, count):
    """Leading right singular vectors of uncentered, standardized changes."""
    d = d.double()
    values, left = torch.linalg.eigh(d @ d.T)
    keep = torch.nonzero(values > values[-1] * 1e-12).flatten().flip(0)[:count]
    if len(keep) == 0:
        raise ValueError("No recording differences")
    q = (d.T @ left[:, keep]) / values[keep].sqrt()
    torch.testing.assert_close(
        q.T @ q, torch.eye(len(keep), dtype=q.dtype), atol=1e-7, rtol=1e-7
    )
    return q.float().contiguous()


class Projection:
    def __init__(self, changes, count):
        self.changes = changes
        self.count = count
        self.cache = {}

    def __call__(self, indices, scale):
        # Training speakers and scaling depend on both inner and outer folds.
        key = (tuple(indices), scale.numpy().tobytes())
        if key not in self.cache:
            self.cache[key] = basis(self.changes[indices] / scale, self.count)
        q = self.cache[key]

        def remove(x):
            return x - (x @ q) @ q.T

        return remove


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if any(not (FITS / f"contrastive-{seed}.npz").exists() for seed in SEEDS):
            run("contrastive", contrastive)
        delta = differences()
        for name, count in REMOVALS.items():
            print("Training", name, flush=True)
            run(name, contrastive, Projection(delta, count))

"""Train shared scream attention and gunshot onset pooling on matched pairs."""
import argparse
from functools import partial

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .audio import table
from .evaluate import save
from .fusion_eval import training_labels
from .fusion_train import combined_features
from .nonlinear_train import OUT, SEEDS, fit_seed
from .temporal_inputs import DIM, frame_file
from .temporal_train import fit_frames, train as train_frames

CONTROLS = ("pointwise", "attention", "temporal")
STRENGTHS = {"hybrid": 0.5, "onset": 1.0, "flat_gun": 0.0}


def fit_router(x, gunshot):
    """Fold the standardization into a single linear decision function."""
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(alpha=100, max_iter=500).fit(
        scaler.transform(x), gunshot
    )
    assert model.n_iter_[0] < model.max_iter
    w = model.coef_[0] / scaler.scale_
    return w, model.intercept_[0] - scaler.mean_ @ w


class SoundRouter:
    """One independent fit per training subset, reused across network seeds."""

    def __init__(self, summaries, labels):
        self.x = summaries.reshape(len(labels) * 6, -1).astype(float)
        self.gunshot = np.repeat(labels == "Gunshot", 6)
        self.fits = {}

    def routes(self, ids, validation):
        key = ids.numpy().tobytes()
        idx = ids.numpy()
        if key not in self.fits:
            self.fits[key] = fit_router(self.x[idx.ravel()], self.gunshot[idx.ravel()])
        w, bias = self.fits[key]
        train = torch.from_numpy(self.gunshot[idx])
        predicted = None
        if validation is not None:
            predicted = torch.from_numpy((self.x[validation.numpy()] @ w + bias) > 0)
        return (train, predicted), (w, bias)


def fit_hybrid(
    ids, seed, epochs, validation=None, *, frames, router, strength, gun_weights=None
):
    routes, (w, bias) = router.routes(ids, validation)
    params = fit_frames(
        ids,
        seed,
        epochs,
        validation,
        frames=frames,
        kernel=1,
        scores_per_frame=1,
        routes=routes,
        gun_weights=gun_weights,
        strength=strength,
    )
    if validation is None:
        params.update(route_weight=w, route_bias=bias)
    return params


def train(method, *, gun_weights=None):
    x = np.load(frame_file("train", "mulaw"), mmap_mode="c")
    assert x.shape == (2160, 26, DIM)
    ids = torch.arange(len(x)).reshape(360, 6)
    files = {r["source"]: r for r in table("sources")}
    speakers = np.array([files[r["source"]]["speaker"] for r in table("train")])
    router = SoundRouter(combined_features("mulaw"), training_labels())
    trainer = partial(
        fit_hybrid,
        frames=torch.from_numpy(x),
        router=router,
        strength=STRENGTHS[method] if gun_weights is None else None,
        gun_weights=gun_weights,
    )
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        print(method, seed, flush=True)
        rows.extend(fit_seed(seed, ids, speakers, method, trainer=trainer))
    save(method + "_training", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*STRENGTHS, "controls"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.method == "controls":
            for name in CONTROLS:
                if any(not (OUT / f"{name}-{s}.npz").is_file() for s in SEEDS):
                    train_frames(name)
        else:
            train(args.method)

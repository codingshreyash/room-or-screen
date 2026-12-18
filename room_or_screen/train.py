"""Fit equal-budget probes and choose cutoffs using out-of-fold training scores."""
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .audio import CACHE, table
from .channels import TRAIN


def assign_paths(groups, sources):
    """Use three distinct paths per event, balanced across both event classes."""
    rng = np.random.default_rng(944)
    assignment = {}
    for target in ("Gunshot", "Screaming"):
        ids = sorted(
            {
                row["source"]
                for row in groups
                if sources[row["source"]]["label"] == target
            }
        )
        assert len(ids) == 60
        rng.shuffle(ids)
        for i, key in enumerate(ids):
            options = [j for j in range(4) if j != i % 4]
            rng.shuffle(options)
            assignment[key] = options
    return np.array([assignment[r["source"]].pop() for r in groups])


def fit(x, y, *, c=0.01):
    scale = StandardScaler()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        model = LogisticRegression(
            C=c,
            class_weight="balanced",
            solver="liblinear",
            random_state=347,
            max_iter=1000,
        )
        model.fit(scale.fit_transform(x), y)
    assert model.n_iter_[0] < model.max_iter
    w = model.coef_[0] / scale.scale_
    b = model.intercept_[0] - w @ scale.mean_
    return np.r_[w, b]


def margins(x, model):
    return x @ model[:-1] + model[-1]


def cutoffs(scores):
    """Column 0 is the reference. One threshold serves both sound types."""
    return np.array(
        [
            0.0,
            np.quantile(scores[:, 0], 0.90, method="higher"),
            np.quantile(scores[:, 1:], 0.20, method="lower"),
        ]
    )


def fit_folds(condition, features, *, c=0.01):
    """Fit on the selected channel per group. Calibrate on each available path."""
    groups = table("train")
    sources = {r["source"]: r for r in table("sources")}
    speakers = np.array([sources[r["source"]]["speaker"] for r in groups])
    cv = list(GroupKFold(4).split(groups, groups=speakers))
    width = features.shape[-1]
    features = features.reshape(len(features), len(groups), 6, width)
    validation = []
    assert np.isfinite(features).all()
    path_index = (
        assign_paths(groups, sources)
        if condition == "mixed"
        else np.zeros(len(groups), int)
    )
    models = []
    limits = []
    for fold in range(4):
        # Each row contains the reference, one common anchor, then one TV per fold.
        # Exclude the entire test fold from all training and calibration steps.
        use = [0, 1] + [j + 2 for j in range(4) if j != fold]
        X = features[:, :, use, :]
        train_x = X[path_index, np.arange(len(groups))]
        truth = np.broadcast_to([0, 1, 1, 1, 1], train_x.shape[:2])
        held = np.full(X.shape[:-1], np.nan)

        def estimate(idx):
            return fit(train_x[idx].reshape(-1, width), truth[idx].reshape(-1), c=c)

        for a, b in cv:
            assert set(speakers[a]).isdisjoint(speakers[b])
            w = estimate(a)
            for channel in range(len(features)):
                held[channel, b] = margins(X[channel, b], w)
        assert np.isfinite(held).all()
        validation.append(held)
        limits.append([cutoffs(z) for z in held])
        models.append(estimate(np.arange(len(groups))))
    return dict(
        models=np.asarray(models),
        limits=np.asarray(limits),
        paths=path_index,
        validation=np.asarray(validation),
    )


def train(condition):
    start = time.monotonic()
    paths = TRAIN if condition in ("mixed", "clean") else (condition,)
    features = np.stack([np.load(CACHE / f"train_{path}.npy") for path in paths])
    fits = fit_folds(condition, features)
    np.savez(CACHE / f"{condition}.npz", **fits)
    print(condition, round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for condition in ["clean", "mixed"]:
            train(condition)

"""Test the two ways of combining layers on identical pairs and brand splits."""

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .evaluate import changes, save, stimulus_rows
from .fusion_train import LAYERS, OUT, PATHS
from .layer_calibration import threshold
from .layer_eval import (
    FOLDS,
    RECIPES,
    SETS,
    Predictions,
    load_features,
    measure,
    predict,
)
from .layer_train import checkpoint
from .train import cutoffs

CONFIRM = ("mulaw", "band", "amr")
SOUNDS = ("Gunshot", "Screaming")
COMBINATIONS = ("joint", "average")


def records(split):
    if split not in ("confirm", "second"):
        return stimulus_rows(split)
    by_id = {r["source"]: r for r in table(split + "/sources")}
    return [by_id[r["source"]] for r in table(split + "/test")]


def features(split, path):
    if split not in ("confirm", "second"):
        return load_features(split, path)
    x = np.load(OUT / f"{split}_{path}.npy", mmap_mode="r")
    return x.reshape(7, len(records(split)), len(FOLDS) + 1, 2048)


def training_labels():
    sources = {r["source"]: r["label"] for r in table("sources")}
    return np.array([sources[r["source"]] for r in table("train")])


def shared_cutoff(baseline, candidate, labels, original):
    """One score cutoff per held-out fold, high enough to keep false alarms down
    and low enough to retain the layer 7 training detections for each sound.
    Column zero holds references; only replay scores determine this cutoff.
    """
    limits = []
    for sound in SOUNDS:
        mask = labels == sound
        n = int(np.count_nonzero(baseline[mask, 1:] > original))
        values = candidate[mask, 1:]
        if n:
            t = threshold(values, n)
            # Resampling a speaker can put equal scores on both sides of
            # the desired rank. The strict > rule must keep the entire tie.
            if np.count_nonzero(values > t) < n:
                t = np.nextafter(t, -np.inf)
            limits.append(t)
    if not limits:
        raise ValueError("No positive training scores from the reference model")
    value = min(limits)
    for sound in SOUNDS:
        mask = labels == sound
        assert (candidate[mask, 1:] > value).sum() >= (
            baseline[mask, 1:] > original
        ).sum()
    return value


def calibrate(path, recipe, method):
    # AMR has no training data. Both its weights and cutoffs come from G.711.
    channel = "mulaw" if path == "amr" else path
    index = PATHS.index(channel) if recipe == "mixed" else 0
    model = channel if recipe == "specialist" else recipe
    with np.load(checkpoint(model, 7)) as old, np.load(OUT / f"{model}.npz") as combo:
        held = combo[method + "_validation"][:, index]
        base = old["validation"][:, index]
        old_limit = old["limits"][:, index, 2 if recipe == "specialist" else 0]
        weights = combo[method]
    labels = training_labels()
    standard = [cutoffs(x)[2] if recipe == "specialist" else 0.0 for x in held]
    preserve = [
        shared_cutoff(b, c, labels, t)
        for b, c, t in zip(base, held, old_limit, strict=True)
    ]
    return weights, {"standard": np.asarray(standard), "preserve": np.asarray(preserve)}


def combined_scores(x, model):
    # Score one layer at a time to avoid a second copy of all 6,144 features.
    slopes = model[:, :-1].reshape(4, len(LAYERS), 2048)
    bias = model[FOLDS, -1, None]
    ref = np.broadcast_to(bias, (len(FOLDS), x.shape[1])).copy()
    tv = ref.copy()
    for j, k in enumerate(LAYERS):
        w = slopes[:, j]
        ref += (x[k - 1, :, 0] @ w.T).T[FOLDS]
        tv += np.einsum("ntd,td->tn", x[k - 1, :, 1:], w[FOLDS])
    return ref, tv


def predictions(x, path, recipe):
    for k in (7, *LAYERS):
        yield f"layer{k}", "standard", predict(x, path, recipe, k)
    for method in COMBINATIONS:
        model, thresholds = calibrate(path, recipe, method)
        ref, tv = combined_scores(x, model)
        for policy, cutoff in thresholds.items():
            yield method, policy, Predictions(ref, tv, cutoff[FOLDS, None])


def comparisons(split, path):
    rows = records(split)
    x = features(split, path)
    indices = {
        sound: [i for i, r in enumerate(rows) if r["label"] == sound]
        for sound in SOUNDS
    }
    summary, intervals, folds = [], [], []
    clean = predict(x, path, "clean", 7)
    for recipe in RECIPES:
        baseline = predict(x, path, recipe, 7)
        for method, policy, model in predictions(x, path, recipe):
            for sound, ix in indices.items():
                key = dict(
                    split=split,
                    channel=path,
                    training=recipe,
                    event=sound,
                    method=method,
                    policy=policy,
                )
                first = baseline.subset(ix).decisions()
                candidate = model.subset(ix)
                last = candidate.decisions()
                clean_goal = int(clean.subset(ix).decisions()[1].sum())
                stats = measure(candidate, clean_goal, int(first[1].sum()))
                summary.append(dict(**key, sources=len(ix), **stats))
                if method not in COMBINATIONS:
                    continue
                for group in range(4):
                    mask = FOLDS == group
                    folds.append(
                        dict(
                            **key,
                            fold=group,
                            cutoff=candidate.cutoff[mask, 0][0],
                            profiles=int(mask.sum()),
                            sources=len(ix),
                            baseline_fp=int(first[0][mask][0].sum()),
                            fp=int(last[0][mask][0].sum()),
                            baseline_tp=int(first[1][mask].sum()),
                            tp=int(last[1][mask].sum()),
                        )
                    )
                if split == "confirm":
                    for metric, change, lo, hi in changes(
                        first, last, [rows[i] for i in ix]
                    ):
                        intervals.append(
                            dict(**key, metric=metric, delta=change, low=lo, high=hi)
                        )
    return summary, intervals, folds


def run():
    results = [[], [], []]
    for split, paths in {**SETS, "confirm": CONFIRM}.items():
        for path in paths:
            for dest, rows in zip(results, comparisons(split, path), strict=True):
                dest.extend(rows)
            print("Scored", split, path, flush=True)
    for key, rows in zip(
        ("fusion", "fusion_changes", "fusion_folds"), results, strict=True
    ):
        save(key, rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

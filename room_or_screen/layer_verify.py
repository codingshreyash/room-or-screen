"""Independently check the layer tables, score order and detection targets."""
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from .audio import ROOT, table
from .layer_train import DIRECTORY, checkpoint
from .verify import check


def read(name):
    with (ROOT / "results" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def match(ref, tv, rate):
    labels = np.repeat([0, 1], ref.size)
    fp, tp, _ = roc_curve(
        labels, np.r_[ref.ravel(), tv.ravel()], drop_intermediate=False
    )
    i = np.searchsorted(np.rint(tp * ref.size), round(float(rate) * ref.size))
    return fp[i]


def verify_metrics(row, ref, tv, cut, extra):
    n = ref.shape[1]
    # Mann-Whitney rank sum, separately for each held-out TV.
    ranks = rankdata(np.concatenate([ref, tv], axis=1), axis=1)
    auc = (ranks[:, n:].sum(axis=1) - n * (n + 1) / 2) / (n * n)
    check(
        row,
        false_alarm=(ref > cut).mean(),
        detection=(tv > cut).mean(),
        auc=auc.mean(),
        fp_at_clean7=match(ref, tv, row["clean7_detection"]),
        fp_at_same7=match(ref - cut, tv - cut, row["same7_detection"]),
    )
    if extra is not None:
        check(
            row,
            train_match_fp=(ref > extra).mean(),
            train_match_detection=(tv > extra).mean(),
        )
    else:
        assert row["train_match_fp"] == row["train_match_detection"] == ""


def check_file(split, path, rows, limits):
    sources = {r["source"]: r for r in table("sources") if r["split"] == split}
    events = np.array(
        [sources[r["source"]]["label"] for r in table("test") if r["source"] in sources]
    )
    folds = np.array([int(p["fold"]) for p in table("profiles")])
    features = np.load(DIRECTORY / f"{split}_{path}.npy", mmap_mode="r").reshape(
        24, len(events), 34, 2048
    )
    idx = {(r["training"], int(r["layer"]), r["event"]): r for r in rows}
    assert len(idx) == len(rows) == 144
    for k in range(1, 25):
        # Use only the correct fold's weights for each TV, with one reference per fold.
        x = features[k - 1]
        for kind in ("clean", "mixed", "specialist"):
            recipe = (
                kind if kind != "specialist" else ("mulaw" if path == "amr" else path)
            )
            with np.load(checkpoint(recipe, k)) as data:
                w = data["models"]
                cut = data["limits"][folds, 0, 2 if kind == "specialist" else 0, None]
            ref = (x[:, 0] @ w[:, :-1].T + w[:, -1]).T[folds]
            tv = np.einsum("ntd,td->tn", x[:, 1:], w[folds, :-1]) + w[folds, -1, None]
            extra = None
            if (path, kind) in (("mulaw", "specialist"), ("band", "mixed")):
                extra = limits[path][k - 1, folds, None]
            for event in ("Gunshot", "Screaming"):
                row = idx[kind, k, event]
                check(
                    row,
                    same7_detection=float(idx[kind, 7, event]["detection"]),
                    clean7_detection=float(idx["clean", 7, event]["detection"]),
                )
                verify_metrics(
                    row, ref[:, events == event], tv[:, events == event], cut, extra
                )


def verify():
    files = defaultdict(list)
    past = {
        (r["split"], r["channel"], r["event"], r["training"], r["cutoff"]): r
        for r in read("specialists")
    }
    for row in read("layers"):
        files[row["split"], row["channel"]].append(row)
        if row["layer"] == "7":
            old = past[
                tuple(
                    row[k] for k in ("split", "channel", "event", "training", "cutoff")
                )
            ]
            check(
                row,
                **{
                    metric: float(old[metric])
                    for metric in ("false_alarm", "detection", "auc")
                },
            )
    assert len(files) == 10
    with np.load(DIRECTORY / "training_cutoffs.npz") as limits:
        for (split, path), rows in files.items():
            check_file(split, path, rows, limits)
            print("Verified", split, path, len(rows), flush=True)
    print("All 1,440 rows verified. Layer 7 matches the earlier experiment.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()

"""Recheck the fusion tables using dense matrix products and empirical ROC curves."""
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .fusion_eval import calibrate, features, records
from .fusion_followup import conservative_limits
from .fusion_train import OUT
from .layer_train import checkpoint
from .layer_verify import read, verify_metrics
from .verify import check


def dense_scores(x, name):
    """Calculate each single layer first, then average actual scores."""
    folds = np.array([int(r["fold"]) for r in table("profiles")])
    single = {}
    for layer in (2, 3, 6, 7):
        with np.load(checkpoint(name, layer)) as old:
            single[layer] = old["models"]
    with np.load(OUT / f"{name}.npz") as fit:
        joint = fit["joint"]
    values = defaultdict(list)
    for i in range(0, x.shape[1], 32):
        block = x[:, i : i + 32]
        for k, w in single.items():
            values["layer" + str(k)].append(block[k - 1] @ w[:, :-1].T + w[:, -1])
        combined = np.concatenate([block[1], block[2], block[5]], axis=-1)
        values["joint"].append(combined @ joint[:, :-1].T + joint[:, -1])
    scores = {}
    for label, blocks in values.items():
        raw = np.concatenate(blocks, axis=0)
        ref = raw[:, 0, folds].T
        tv = raw[:, 1 + np.arange(len(folds)), folds].T
        scores[label] = np.stack([ref, tv])
    scores["average"] = np.mean(
        [scores[k] for k in ("layer2", "layer3", "layer6")], axis=0
    )
    return scores


def verify_series(split, path, recipe, rows):
    name = recipe if recipe != "specialist" else ("mulaw" if path == "amr" else path)
    data = dense_scores(features(split, path), name)
    labels = np.array([r["label"] for r in records(split)])
    folds = np.array([int(r["fold"]) for r in table("profiles")])
    cuts = {}
    for k in (2, 3, 6, 7):
        with np.load(checkpoint(name, k)) as baseline:
            cuts["layer" + str(k), "standard"] = baseline["limits"][
                :, 0, 2 if recipe == "specialist" else 0
            ]
    for m in ("average", "joint"):
        for policy, c in calibrate(path, recipe, m)[1].items():
            cuts[m, policy] = c
    for r in rows:
        mask = labels == r["event"]
        ref, tv = data[r["method"]][:, :, mask]
        cut = cuts[r["method"], r["policy"]][folds, None]
        verify_metrics(
            dict(r, train_match_fp="", train_match_detection=""), ref, tv, cut, None
        )
        check(r, sources=mask.sum())


def verify_second():
    x = features("second", "mulaw")
    data = dense_scores(x, "mulaw")
    labels = np.array([r["label"] for r in records("second")])
    folds = np.array([int(r["fold"]) for r in table("profiles")])
    with np.load(checkpoint("mulaw", 7)) as fit:
        old = fit["limits"][folds, 0, 2, None]
    common = calibrate("mulaw", "specialist", "joint")[1]["preserve"]
    cuts = {"preserve": common, "conservative": conservative_limits()}
    for r in read("fusion_second"):
        idx = labels == r["event"]
        i = 0 if r["metric"] == "false_alarm" else 1
        before = (data["layer7"][i][:, idx] > old).mean()
        after = (data["joint"][i][:, idx] > cuts[r["policy"]][folds, None]).mean()
        check(r, layer7=before, joint=after, delta=after - before, sources=idx.sum())


def verify_diagnostic():
    rows = read("fusion_diagnostic")
    assert len(rows) == 4
    folds = np.array([int(r["fold"]) for r in table("profiles")])
    with np.load(checkpoint("mulaw", 7)) as fit:
        base = fit["limits"][folds, 0, 2, None]
    cuts = calibrate("mulaw", "specialist", "joint")[1]["preserve"][folds, None]
    for split in ("confirm", "second"):
        data = dense_scores(features(split, "mulaw"), "mulaw")
        labels = np.array([r["label"] for r in records(split)])
        old = data["layer7"] > base
        margins = data["joint"] - cuts
        subset = [r for r in rows if r["split"] == split]
        assert {r["event"] for r in subset} == set(labels)
        scores = []
        for r in subset:
            mask = labels == r["event"]
            n = int(old[1][:, mask].sum())
            scores.append(np.sort(margins[1][:, mask].ravel())[-n])
        cutoff = min(scores)
        for r in subset:
            mask = labels == r["event"]
            fp = int(old[0][:, mask].sum())
            check(
                r,
                test_label_shift=cutoff,
                must_exceed_for_fewer_fp=np.sort(margins[0][:, mask].ravel())[-fp],
                layer7_fp=old[0][:, mask].mean(),
                joint_fp=(margins[0][:, mask] >= cutoff).mean(),
                layer7_detection=old[1][:, mask].mean(),
                joint_detection=(margins[1][:, mask] >= cutoff).mean(),
            )


def verify():
    prior = {
        (r["split"], r["channel"], r["training"], r["event"], "layer" + r["layer"]): r
        for r in read("layers")
    }
    groups = defaultdict(list)
    index = {}
    for row in read("fusion"):
        key = tuple(row[k] for k in ("split", "channel", "training", "event", "method"))
        groups[key[:3]].append(row)
        index[(*key, row["policy"])] = row
        if key in prior:
            check(
                row,
                **{
                    k: float(prior[key][k]) for k in ("false_alarm", "detection", "auc")
                },
            )
    assert len(index) == 624 and len(groups) == 39
    for key, rows in groups.items():
        assert len(rows) == 16
        verify_series(*key, rows)
        for r in rows:
            check(
                r,
                same7_detection=float(
                    index[(*key, r["event"], "layer7", "standard")]["detection"]
                ),
                clean7_detection=float(
                    index[(*key[:2], "clean", r["event"], "layer7", "standard")][
                        "detection"
                    ]
                ),
            )
    for r in read("fusion_changes"):
        key = tuple(r[k] for k in ("split", "channel", "training", "event"))
        old = index[(*key, "layer7", "standard")]
        new = index[(*key, r["method"], r["policy"])]
        # Recover integer counts before subtracting the two rounded CSV rates.
        size = int(old["sources"]) * len(table("profiles"))
        before = round(float(old[r["metric"]]) * size)
        after = round(float(new[r["metric"]]) * size)
        check(r, delta=(after - before) / size)
    print("Verified 624 rows and their layer 7 targets.", flush=True)
    verify_second()
    verify_diagnostic()
    print("Verified the follow-up rates and retrospective shifts.", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()

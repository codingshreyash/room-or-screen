"""Recompute each TV's scores independently. Check the CSVs against scikit-learn."""
import csv
from math import ceil, isclose

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from .audio import CACHE, ROOT, table
from .channels import TEST, TRAIN

POLICIES = ("zero", "limit_false_alarms", "retain_replays")
PROFILES = table("profiles")


def read(name, fields, expected):
    with (ROOT / "results" / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[k] for k in fields): row for row in rows}
    assert len(rows) == len(index) == expected, name
    return index


def check(row, **expected):
    for key, value in expected.items():
        if not isclose(float(row[key]), value, abs_tol=1e-7):
            raise AssertionError((row, key, value))


def load_fit(kind, channel):
    if kind == "specialist":
        filename = "mulaw" if channel == "amr" else channel
        index = 0
    else:
        filename = kind
        index = TRAIN.index("mulaw" if channel in ("amr", "band") else channel)
    with np.load(CACHE / f"{filename}.npz") as data:
        return data["models"], data["limits"][:, index]


def check_profiles(key, x, details, device):
    _, channel, _, kind = key
    models, thresholds = load_fit(kind, channel)
    n = len(x)
    truth = np.repeat([0, 1], n)
    stats = []
    pairs = []
    for j, profile in enumerate(PROFILES, 1):
        name = profile["name"]
        fold = int(profile["fold"])
        w = models[fold]
        pair = np.concatenate([x[:, 0], x[:, j]]) @ w[:-1] + w[-1]
        pairs.append(pair)
        auc = roc_auc_score(truth, pair)
        summary = []
        for policy, limit in zip(POLICIES, thresholds[fold], strict=True):
            fp, tp = (pair > limit).reshape(2, n).sum(axis=1)
            summary.append((fp / n, tp / n, auc))
            if details:
                check(
                    details[key + (policy, name)],
                    fold=fold,
                    sources=n,
                    threshold=limit,
                    false_alarms=fp,
                    detections=tp,
                    auc=auc,
                )
            if (kind, policy) in (("clean", "zero"), ("specialist", "retain_replays")):
                check(
                    device[key[:3] + (name,)],
                    fold=fold,
                    **{kind + "_false_alarm": fp / n, kind + "_detection": tp / n},
                )
        stats.append(summary)
    return np.mean(stats, axis=0), np.array(pairs)


def check_roc(row, pairs, goal):
    n = pairs.shape[1] // 2
    truth = np.tile(np.repeat([0, 1], n), len(pairs))
    fpr, tpr, _ = roc_curve(truth, pairs.ravel(), drop_intermediate=False)
    size = n * len(pairs)
    hits = np.rint(tpr * size).astype(int)
    check(
        row,
        baseline_detection=goal / size,
        fp_at_baseline=fpr[np.searchsorted(hits, goal)],
        fp_at_80=fpr[np.searchsorted(hits, ceil(0.8 * size))],
    )


def cases():
    sources = {r["source"]: r for r in table("sources")}
    items = [sources[t["source"]] for t in table("test")]
    for split, paths in [
        ("test", TEST),
        ("fresh", ("amr", "band", "mulaw")),
        ("check", ("mulaw", "band")),
    ]:
        labels = np.array([r["label"] for r in items if r["split"] == split])
        for channel in paths:
            raw = np.load(CACHE / f"{split}_{channel}.npy", mmap_mode="r").reshape(
                len(labels), 34, 2048
            )
            for event in ("Gunshot", "Screaming"):
                yield (split, channel, event), raw[labels == event]


def verify():
    base = ("split", "channel", "event", "training")
    fields = base + ("cutoff",)
    results = read("summary", fields, 72)
    details = read("by_tv", fields + ("tv",), 2376)
    other = read("specialists", fields, 180)
    matched = read("matched_detection", base, 60)
    device = read("specialist_by_tv", base[:3] + ("tv",), 660)
    count = 0
    for (split, channel, event), x in cases():
        for kind in ("clean", "mixed", "specialist"):
            key = (split, channel, event, kind)
            primary = kind != "specialist" and (
                split == "test" or (split == "fresh" and channel == "amr")
            )
            stats, pairs = check_profiles(key, x, details if primary else None, device)
            count += len(pairs)
            for policy, (fa, tp, auc) in zip(POLICIES, stats, strict=True):
                dest = key + (policy,)
                check(other[dest], false_alarm=fa, detection=tp, auc=auc)
                if primary:
                    check(
                        results[dest],
                        sources=len(x),
                        profiles=33,
                        false_alarm=fa,
                        detection=tp,
                        auc=auc,
                    )
            if kind == "clean":
                goal = np.count_nonzero(pairs[:, len(x) :] > 0)
            check_roc(matched[key], pairs, goal)
    print(
        f"Verified {count} per-TV AUCs, {len(other)} rate pairs and {len(matched)} ROC comparisons."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()

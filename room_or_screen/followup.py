"""Channel-specific fits and retrospective comparisons at equal detection."""
import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE
from .channels import TEST, TRAIN
from .evaluate import POLICIES, PROFILES, changes, rank, save, scores, stimulus_rows
from .train import train


def matched(ref, tv, n):
    """Return the false alarm rate at the nth highest replay score on the test set."""
    if not 0 < n <= tv.size:
        raise ValueError("Invalid replay count")
    cutoff = np.partition(tv.ravel(), tv.size - n)[tv.size - n]
    return (ref >= cutoff).mean()


def predictions(x, path, training):
    # AMR is held out. Use the narrowband G.711 specialist on AMR.
    if training == "specialist":
        checkpoint = "mulaw" if path == "amr" else path
        index = 0
    else:
        checkpoint = training
        index = TRAIN.index("mulaw" if path in ("amr", "band") else path)
    with np.load(CACHE / f"{checkpoint}.npz") as model:
        ref, tv = scores(x, model)
        folds = [int(p["fold"]) for p in PROFILES]
        limits = model["limits"][folds, index]
    return ref, tv, limits


def compare(x, common):
    """Score the three fits on identical clips and return decisions for paired checks."""
    rates, roc, outcomes = [], [], {}
    for training in ("clean", "mixed", "specialist"):
        ref, tv, limits = predictions(x, common["channel"], training)
        if training == "clean":
            goal = int((tv > 0).sum())
        roc.append(
            dict(
                **common,
                training=training,
                baseline_detection=goal / tv.size,
                fp_at_baseline=matched(ref, tv, goal),
                fp_at_80=matched(ref, tv, int(np.ceil(tv.size * 0.80))),
            )
        )
        auc = rank(ref, tv).mean()
        for policy, threshold in zip(POLICIES, limits.T, strict=True):
            fp, tp = ref > threshold[:, None], tv > threshold[:, None]
            outcomes[training, policy] = (fp, tp)
            rates.append(
                dict(
                    **common,
                    training=training,
                    cutoff=policy,
                    false_alarm=fp.mean(),
                    detection=tp.mean(),
                    auc=auc,
                )
            )
    return (
        rates,
        roc,
        outcomes["clean", "zero"],
        outcomes["specialist", "retain_replays"],
    )


def evaluate():
    rates, roc, deltas, devices = [], [], [], []
    for split, paths in [
        ("test", TEST),
        ("fresh", ("amr", "band", "mulaw")),
        ("check", ("mulaw", "band")),
    ]:
        rows = stimulus_rows(split)
        for path in paths:
            features = np.load(CACHE / f"{split}_{path}.npy", mmap_mode="r").reshape(
                len(rows), len(PROFILES) + 1, 2048
            )
            for event in ("Gunshot", "Screaming"):
                common = dict(split=split, channel=path, event=event)
                ix = [i for i, r in enumerate(rows) if r["label"] == event]
                summary, points, baseline, specialist = compare(features[ix], common)
                rates.extend(summary)
                roc.extend(points)
                for metric, delta, lo, hi in changes(
                    baseline, specialist, [rows[i] for i in ix]
                ):
                    deltas.append(
                        dict(
                            **common,
                            metric=metric,
                            specialist_minus_clean=delta,
                            low=lo,
                            high=hi,
                        )
                    )
                for i, p in enumerate(PROFILES):
                    devices.append(
                        dict(
                            **common,
                            tv=p["name"],
                            fold=p["fold"],
                            clean_false_alarm=baseline[0][i].mean(),
                            clean_detection=baseline[1][i].mean(),
                            specialist_false_alarm=specialist[0][i].mean(),
                            specialist_detection=specialist[1][i].mean(),
                        )
                    )
    save("specialists", rates)
    save("matched_detection", roc)
    save("specialist_changes", deltas)
    save("specialist_by_tv", devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-only", action="store_true", help="reuse the four fitted specialists"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if not args.score_only:
            for key in ["mulaw", "g722", "opus", "band"]:
                train(key)
        evaluate()

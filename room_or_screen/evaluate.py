"""Report false alarms, replay detections and ranking for each channel and TV."""
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE, ROOT, table
from .channels import TEST, TRAIN
from .train import margins

POLICIES = ("zero", "limit_false_alarms", "retain_replays")
PROFILES = table("profiles")
SOURCES = {r["source"]: r for r in table("sources")}


def save(name, rows):
    path = ROOT / "results" / (name + ".csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )


def stimulus_rows(split):
    return [
        SOURCES[r["source"]]
        for r in table("test")
        if SOURCES[r["source"]]["split"] == split
    ]


def scores(features, model):
    # A reference has one score per fold. Keep it paired with the corresponding TV.
    values = np.stack([margins(features, w) for w in model["models"]])
    folds = np.array([int(r["fold"]) for r in PROFILES])
    ref = values[folds, :, 0]
    tv = values[folds, :, 1 + np.arange(len(folds))]
    return ref, tv


def rank(ref, tv):
    diff = tv[:, :, None] - ref[:, None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(1, 2))


def weights(labels, rng):
    ids, index = np.unique(labels, return_inverse=True)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=4000)[:, index]
    return w / w.sum(1, keepdims=True)


def changes(old, new, rows):
    """Resample paired speakers and brands. Keep repetitions of a clip together."""
    rng = np.random.default_rng(931)
    speaker = weights([r["speaker"] for r in rows], rng)
    brands = weights([r["brand"] for r in PROFILES], rng)
    for before, after, metric in zip(
        old, new, ("false_alarm", "detection"), strict=True
    ):
        d = after.astype(float) - before
        samples = ((brands @ d) * speaker).sum(1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        yield metric, d.mean(), lo, hi


def compare(split, path):
    rows = stimulus_rows(split)
    x = np.load(CACHE / f"{split}_{path}.npy").reshape(
        len(rows), len(PROFILES) + 1, 2048
    )
    assert np.isfinite(x).all()
    calibrator = "mulaw" if path in ("band", "amr") else path
    channel_index = TRAIN.index(calibrator)
    detail = []
    summary = []
    diffs = []
    for target in ("Gunshot", "Screaming"):
        ix = np.flatnonzero([r["label"] == target for r in rows])
        common = dict(split=split, channel=path, event=target)
        outcomes = {}
        for kind in ("clean", "mixed"):
            with np.load(CACHE / f"{kind}.npz") as fit:
                ref, tv = scores(x[ix], fit)
                thresholds = fit["limits"][:, channel_index]
            auc = rank(ref, tv)
            for col, name in enumerate(POLICIES):
                threshold = np.array(
                    [thresholds[int(r["fold"]), col] for r in PROFILES]
                )
                fp = ref > threshold[:, None]
                tp = tv > threshold[:, None]
                outcomes[kind, name] = (fp, tp)
                keys = dict(**common, training=kind, cutoff=name)
                summary.append(
                    dict(
                        **keys,
                        sources=len(ix),
                        profiles=len(PROFILES),
                        false_alarm=fp.mean(),
                        detection=tp.mean(),
                        auc=auc.mean(),
                    )
                )
                for i, p in enumerate(PROFILES):
                    detail.append(
                        dict(
                            **keys,
                            tv=p["name"],
                            fold=p["fold"],
                            threshold=threshold[i],
                            sources=len(ix),
                            false_alarms=int(fp[i].sum()),
                            detections=int(tp[i].sum()),
                            auc=auc[i],
                        )
                    )
        for policy in POLICIES:
            for metric, delta, lo, hi in changes(
                outcomes["clean", policy],
                outcomes["mixed", policy],
                [rows[j] for j in ix],
            ):
                diffs.append(
                    dict(
                        **common,
                        cutoff=policy,
                        metric=metric,
                        mixed_minus_clean=delta,
                        low=lo,
                        high=hi,
                    )
                )
    return summary, detail, diffs


def run():
    all_rows = [[], [], []]
    for split, path in [("test", p) for p in TEST] + [("fresh", "amr")]:
        for dest, rows in zip(all_rows, compare(split, path)):
            dest.extend(rows)
    for name, rows in zip(("summary", "by_tv", "differences"), all_rows):
        save(name, rows)
    for r in all_rows[0]:
        if r["cutoff"] == "zero" or r["channel"] in ("band", "amr"):
            print(
                r["split"],
                r["channel"],
                r["event"],
                r["training"],
                r["cutoff"],
                "FP %.1f%% detected %.1f%% AUC %.3f"
                % (100 * r["false_alarm"], 100 * r["detection"], r["auc"]),
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

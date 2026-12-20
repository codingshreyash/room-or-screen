"""Recount decisions by brand and check paired intervals by speaker and brand."""
import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .evaluate import PROFILES
from .fusion_eval import SOUNDS, records
from .layer_eval import FOLDS
from .layer_verify import read
from .nonlinear_train import SEEDS
from .separate_eval import SETS
from .separate_verify import draws
from .sound_thresholds import DIRECTORY, RULES
from .verify import check


def check_row(row, predictions):
    fp, tp = predictions
    check(
        row,
        sources=fp.shape[1],
        profiles=fp.shape[0],
        comparisons=fp.size,
        false_alarms=fp.sum(),
        detections=tp.sum(),
        false_alarm=fp.mean(),
        detection=tp.mean(),
    )


def check_intervals(rows, decisions, sources, brands):
    rng = np.random.default_rng(931)
    speakers, sw = draws([r["speaker"] for r in sources], rng)
    devices, bw = draws(brands, rng)
    cells = (devices[:, None] * sw.shape[1] + speakers).ravel()
    for r in rows:
        after = decisions[r["rule"], int(r["seed"])]
        before = decisions[r["baseline"], int(r["seed"])]
        for k, diff in zip(
            ("false_alarm", "detection"), after.astype(int) - before, strict=True
        ):
            grouped = np.bincount(cells, weights=diff.ravel()).reshape(
                bw.shape[1], sw.shape[1]
            )
            lo, hi = np.percentile(((bw @ grouped) * sw).sum(axis=1), [2.5, 97.5])
            check(r, **{k + "_delta": diff.mean(), k + "_low": lo, k + "_high": hi})


def verify():
    with np.load(DIRECTORY / "cutoffs.npz") as data:
        cuts = dict(data)
    files = {r["source"]: r["speaker"] for r in table("sources")}
    training = {files[r["source"]] for r in table("train")}
    assert len(training) == 24
    reported = read("thresholds_training")
    assert len(reported) == 120
    for r in reported:
        check(
            r,
            cutoff=cuts[r["rule"] + "_" + r["seed"]][
                int(r["fold"]), SOUNDS.index(r["event"])
            ],
        )
        if r["rule"] in ("joint", "shared"):
            assert int(r["detections"]) >= int(r["target"])
    sets = read("thresholds")
    pooled = read("thresholds_pooled")
    per_brand = read("thresholds_brands")
    deltas = read("thresholds_changes")
    assert (len(sets), len(pooled), len(per_brand), len(deltas)) == (360, 60, 1140, 72)
    brands = np.array([r["brand"] for r in PROFILES])
    for path in ("mulaw", "amr"):
        clips, blocks = [], []
        changed = np.zeros((2, 2), dtype=int)
        for split, paths in SETS.items():
            if path not in paths:
                continue
            with np.load(DIRECTORY / f"{split}_{path}.npz") as data:
                routes = 1 - data["gunshot"].astype(int)
                decisions = {}
                for rule in RULES:
                    for seed in SEEDS:
                        model = "pointwise" if rule == "equal" else "frequency"
                        threshold = cuts[f"{rule}_{seed}"][FOLDS[None, :, None], routes]
                        decisions[rule, seed] = data[f"{model}_{seed}"] > threshold
            details = records(split)
            assert training.isdisjoint(r["speaker"] for r in details)
            labels = np.array([r["label"] for r in details])
            # Trace every changed gunshot decision in the main comparison.
            before = decisions["shared", 347]
            after = decisions["separate", 347]
            gunshots = (before != after) & (labels == "Gunshot")
            for route in range(2):
                changed[route] += (gunshots & (routes == route)).sum(axis=(1, 2))
            for r in sets:
                if (r["channel"], r["split"]) == (path, split):
                    flag = decisions[r["rule"], int(r["seed"])]
                    check_row(r, flag[:, :, labels == r["event"]])
            blocks.append(decisions)
            clips.extend(details)
        for route, name in enumerate(SOUNDS):
            print(
                path,
                "changed gunshot decisions predicted as",
                name,
                "references",
                changed[route, 0],
                "replays",
                changed[route, 1],
            )
        for sound in SOUNDS:
            mask = np.array([r["label"] == sound for r in clips])
            subset = {
                k: np.concatenate([p[k] for p in blocks], axis=2)[:, :, mask]
                for k in blocks[0]
            }

            def select(rows):
                return [r for r in rows if (r["channel"], r["event"]) == (path, sound)]

            for r in select(pooled):
                check_row(r, subset[r["rule"], int(r["seed"])])
            for r in select(per_brand):
                values = subset[r["rule"], int(r["seed"])]
                check_row(r, values[:, brands == r["brand"]])
            check_intervals(
                select(deltas),
                subset,
                [r for r in clips if r["label"] == sound],
                brands,
            )
    print("Verified all set, pooled and brand counts and paired intervals.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()

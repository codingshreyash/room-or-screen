"""Apply fixed replay thresholds and compare the same pairs by set and TV brand."""
import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import PROFILES, changes, save
from .fusion_eval import SOUNDS, records
from .layer_eval import FOLDS
from .layer_verify import read
from .nonlinear_train import SEEDS
from .separate_eval import SETS
from .sound_thresholds import DIRECTORY, RULES, decisions


def classify(batch, cutoffs):
    """The two inputs are scores and predicted sounds. There are no event labels."""
    out = {}
    for seed in SEEDS:
        for rule in RULES:
            model = "pointwise" if rule == "equal" else "frequency"
            scores = batch[f"{model}_{seed}"]
            limits = cutoffs[f"{rule}_{seed}"][FOLDS].T[..., None]
            out[rule, seed] = decisions(scores, batch["gunshot"], limits)
    return out


def metrics(flags):
    fp, tp = flags
    return dict(
        sources=fp.shape[1],
        profiles=fp.shape[0],
        comparisons=fp.size,
        false_alarms=fp.sum(),
        detections=tp.sum(),
        false_alarm=fp.mean(),
        detection=tp.mean(),
    )


def rate_rows(channel, labels, results, *, by_brand=False, **extra):
    brands = np.array([p["brand"] for p in PROFILES])
    for event in SOUNDS:
        for (rule, seed), flags in results.items():
            meta = dict(channel=channel, event=event, rule=rule, seed=seed, **extra)
            selected = flags[:, :, labels == event]
            if by_brand:
                for brand in np.unique(brands):
                    yield dict(
                        **meta, brand=brand, **metrics(selected[:, brands == brand])
                    )
            else:
                yield dict(**meta, **metrics(selected))


def differences(channel, rows, results):
    for event in SOUNDS:
        mask = np.array([r["label"] == event for r in rows])
        selected = [r for r in rows if r["label"] == event]
        for seed in SEEDS:
            for rule in ("separate", "joint"):
                after = results[rule, seed][:, :, mask]
                for baseline in ("equal", "shared", "original"):
                    before = results[baseline, seed][:, :, mask]
                    row = dict(
                        channel=channel,
                        event=event,
                        seed=seed,
                        rule=rule,
                        baseline=baseline,
                    )
                    for name, d, low, high in changes(before, after, selected):
                        row[name + "_delta"] = d
                        row[name + "_low"] = low
                        row[name + "_high"] = high
                    yield row


def verify_controls(pooled):
    prior = {
        (r["channel"], r["event"], int(r["seed"]), r["method"]): r
        for r in read("frequency_pooled")
        if r["policy"] == "preserve"
    }
    prior.update(
        {
            (r["channel"], r["event"], int(r["seed"]), "shared"): r
            for r in read("frequency_calibration")
        }
    )
    controls = {"equal": "pointwise", "original": "frequency", "shared": "shared"}
    for row in pooled:
        if row["rule"] in controls:
            old = prior[
                row["channel"], row["event"], row["seed"], controls[row["rule"]]
            ]
            for k in ("comparisons", "false_alarms", "detections"):
                assert int(old[k]) == row[k], (row, k, old[k])


def evaluate():
    with np.load(DIRECTORY / "cutoffs.npz") as values:
        cuts = dict(values)
    sets, pooled, brands, deltas = [], [], [], []
    for path in ("mulaw", "amr"):
        parts = {}
        for split, paths in SETS.items():
            if path in paths:
                with np.load(DIRECTORY / f"{split}_{path}.npz") as scores:
                    parts[split] = classify(dict(scores), cuts)
        # Decisions for this entire codec are fixed before reading the labels.
        rows = []
        for split, flags in parts.items():
            locations = records(split)
            rows.extend(locations)
            sets.extend(
                rate_rows(
                    path, np.array([r["label"] for r in locations]), flags, split=split
                )
            )
        joined = {
            k: np.concatenate([part[k] for part in parts.values()], axis=2)
            for k in next(iter(parts.values()))
        }
        labels = np.array([r["label"] for r in rows])
        assert len(rows) == (1404 if path == "mulaw" else 828)
        pooled.extend(rate_rows(path, labels, joined))
        brands.extend(rate_rows(path, labels, joined, by_brand=True))
        deltas.extend(differences(path, rows, joined))
    verify_controls(pooled)
    for name, rows in (
        ("thresholds", sets),
        ("thresholds_pooled", pooled),
        ("thresholds_brands", brands),
        ("thresholds_changes", deltas),
    ):
        save(name, rows)
        print(name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

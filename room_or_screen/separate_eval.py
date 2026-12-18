"""Compare unequal and equal recording penalties on the same TV profiles."""
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .adversarial_inputs import EVALUATION, SWAPS
from .adversarial_train import STRENGTHS
from .contrastive_eval import report
from .cue_diagnostic import diagnose
from .cue_eval import retrospective
from .evaluate import changes, save
from .fusion_eval import SOUNDS, features, records
from .layer_eval import Predictions, predict
from .nonlinear_eval import neural_models
from .nonlinear_train import SEEDS
from .separate_train import PENALTIES

SETS = {**EVALUATION, "check": ("mulaw",)}
NETWORKS = ("contrastive", *STRENGTHS, *PENALTIES)


def combine(parts):
    """Keep one fixed cutoff per TV group across all sets on a channel."""
    first = parts[0].cutoff
    assert all(np.array_equal(p.cutoff, first) for p in parts)
    return Predictions(
        np.concatenate([p.ref for p in parts], axis=1),
        np.concatenate([p.tv for p in parts], axis=1),
        first,
    )


def pooled_rates(channel, fits, rows, *, baseline="contrastive"):
    for sound in SOUNDS:
        ix = [i for i, row in enumerate(rows) if row["label"] == sound]
        selected = [rows[i] for i in ix]
        decisions = {k: v.subset(ix).decisions() for k, v in fits.items()}
        for (method, seed, policy), (fp, tp) in decisions.items():
            if method == "layer7":
                continue
            before = decisions[baseline, seed, policy]
            row = dict(
                channel=channel,
                event=sound,
                method=method,
                seed=seed,
                policy=policy,
                sources=len(ix),
                comparisons=tp.size,
                false_alarms=fp.sum(),
                detections=tp.sum(),
                false_alarm=fp.mean(),
                detection=tp.mean(),
            )
            for metric, delta, low, high in changes(before, (fp, tp), selected):
                row[metric + "_delta"] = delta
                row[metric + "_low"] = low
                row[metric + "_high"] = high
            yield row


def evaluate():
    save(
        "separate_swaps",
        [
            r
            for method in NETWORKS
            for seed in SEEDS
            for r in diagnose(method, seed, SWAPS)
        ],
    )
    totals, groups, pooled = [], [], []
    for path in ("mulaw", "amr"):
        parts = defaultdict(list)
        rows = []
        for split, paths in SETS.items():
            if path not in paths:
                continue
            x = features(split, path)
            fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
            for name in NETWORKS:
                fits.update({(m, s, p): f for m, s, p, f in neural_models(x, name)})
            # Keep per-set counts and rankings. Compute paired changes on the pool.
            report(split, path, fits, (), (), totals, groups, [])
            rows.extend(records(split))
            for key, pred in fits.items():
                parts[key].append(pred)
        joined = {key: combine(chunk) for key, chunk in parts.items()}
        if path == "mulaw":
            save(
                "separate_diagnostic",
                list(retrospective("pooled", joined, PENALTIES, rows=rows)),
            )
        pooled.extend(pooled_rates(path, joined, rows))
        save("separate_pooled", pooled)
        print("Pooled", path, len(rows), "events", flush=True)
    save("separate", totals)
    save("separate_folds", groups)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

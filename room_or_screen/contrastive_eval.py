"""Compare matched training and single-clip baselines on the same held-out clips."""
from threadpoolctl import threadpool_limits

from .contrastive_inputs import SETS
from .contrastive_train import METHODS
from .evaluate import changes, rank, save
from .fusion_eval import SOUNDS, calibrate, features, records
from .fusion_followup import conservative_limits
from .layer_eval import FOLDS
from .nonlinear_eval import models, neural_models


def ordering(ref, tv):
    """Within-pair ranking, independent of any deployed decision cutoff."""
    return ((tv > ref) + 0.5 * (tv == ref)).mean()


def evaluate(split, channel, linear, limits, totals, groups, differences):
    x = features(split, channel)
    fits = {(m, s, p): f for m, s, p, f in models(x, linear, limits)}
    for method in METHODS:
        fits.update({(m, s, p): f for m, s, p, f in neural_models(x, method)})
    report(
        split,
        channel,
        fits,
        METHODS,
        ("layer7", "linear", "mlp"),
        totals,
        groups,
        differences,
    )


def report(split, channel, fits, candidates, baselines, totals, groups, differences):
    rows = records(split)
    for sound in SOUNDS:
        ix = [i for i, r in enumerate(rows) if r["label"] == sound]
        selected = [rows[i] for i in ix]
        predictions = {k: fit.subset(ix) for k, fit in fits.items()}
        for (method, seed, policy), pred in predictions.items():
            key = dict(
                split=split,
                channel=channel,
                event=sound,
                method=method,
                seed=seed,
                policy=policy,
            )
            fp, tp = pred.decisions()
            totals.append(
                dict(
                    **key,
                    sources=len(ix),
                    false_alarm=fp.mean(),
                    detection=tp.mean(),
                    auc=rank(pred.ref, pred.tv).mean(),
                    pair_order=ordering(pred.ref, pred.tv),
                )
            )
            for fold in range(4):
                mask = FOLDS == fold
                groups.append(
                    dict(
                        **key,
                        fold=fold,
                        profiles=int(mask.sum()),
                        sources=len(ix),
                        cutoff=pred.cutoff[mask][0, 0],
                        fp=int(fp[mask][0].sum()),
                        tp=int(tp[mask].sum()),
                    )
                )
            if method not in candidates:
                continue
            for baseline in baselines:
                base_seed = "" if baseline in ("layer7", "linear") else seed
                rule = "standard" if baseline == "layer7" else policy
                before = predictions[baseline, base_seed, rule].decisions()
                for metric, d, low, high in changes(before, (fp, tp), selected):
                    differences.append(
                        dict(
                            **key,
                            baseline=baseline,
                            metric=metric,
                            delta=d,
                            low=low,
                            high=high,
                        )
                    )
    print("Scored", split, channel, flush=True)


def run():
    totals, groups, differences = [], [], []
    linear, limits = calibrate("mulaw", "specialist", "joint")
    limits["conservative"] = conservative_limits()
    for split, paths in SETS.items():
        for channel in paths:
            evaluate(split, channel, linear, limits, totals, groups, differences)
    save("contrastive", totals)
    save("contrastive_folds", groups)
    save("contrastive_changes", differences)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

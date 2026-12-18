"""Evaluate fixed model weights and training cutoffs on held-out TV brands."""
import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import changes, rank, save
from .fusion_eval import SOUNDS, calibrate, combined_scores, features, records
from .fusion_followup import conservative_limits, diagnostic
from .fusion_train import LAYERS
from .layer_eval import FOLDS, Predictions, predict
from .nonlinear_inputs import PATHS
from .nonlinear_train import OUT, SEEDS

POLICIES = ("conservative", "preserve")


def scores(x, params):
    ref = np.empty((len(FOLDS), x.shape[1]))
    tv = np.empty_like(ref)
    for fold in range(4):
        mask = FOLDS == fold
        ix = np.r_[0, 1 + np.flatnonzero(mask)]
        w = params["weight"][fold].astype(float)
        for i in range(0, x.shape[1], 32):
            block = slice(i, i + 32)
            z = np.concatenate(
                [x[k - 1, block][:, ix] for k in LAYERS], axis=-1
            ).astype(float)
            z = (z - params["mean"][fold]) / params["scale"][fold]
            h = np.maximum(z @ w.T + params["bias"][fold], 0)
            y = h @ params["output"][fold, 0] + params["intercept"][fold, 0]
            ref[mask, block] = y[:, 0]
            tv[mask, block] = y[:, 1:].T
    assert np.isfinite(ref).all() and np.isfinite(tv).all()
    return ref, tv


def models(x, linear, limits):
    yield "layer7", "", "standard", predict(x, "mulaw", "specialist", 7)
    ref, tv = combined_scores(x, linear)
    for policy in POLICIES:
        yield "linear", "", policy, Predictions(ref, tv, limits[policy][FOLDS, None])
    yield from neural_models(x, "mlp")


def neural_models(x, method):
    for seed in SEEDS:
        with np.load(OUT / f"{method}-{seed}.npz") as p:
            ref, tv = scores(x, dict(p))
            for policy in POLICIES:
                yield method, seed, policy, Predictions(ref, tv, p[policy][FOLDS, None])


def run():
    totals, comparisons, groups, shifts = [], [], [], []
    linear, limits = calibrate("mulaw", "specialist", "joint")
    limits["conservative"] = conservative_limits()
    for split, paths in PATHS.items():
        rows = records(split)
        for path in paths:
            x = features(split, path)
            fits = {
                (m, seed, policy): fit
                for m, seed, policy, fit in models(x, linear, limits)
            }
            base = fits["layer7", "", "standard"]
            for (method, seed, policy), fit in fits.items():
                for sound in SOUNDS:
                    ix = [i for i, r in enumerate(rows) if r["label"] == sound]
                    key = dict(
                        split=split,
                        channel=path,
                        event=sound,
                        method=method,
                        seed=seed,
                        policy=policy,
                    )
                    pred = fit.subset(ix)
                    fp, tp = pred.decisions()
                    totals.append(
                        dict(
                            **key,
                            sources=len(ix),
                            false_alarm=fp.mean(),
                            detection=tp.mean(),
                            auc=rank(pred.ref, pred.tv).mean(),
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
                    if method != "mlp":
                        continue
                    for name, other in (
                        ("layer7", base),
                        ("linear", fits["linear", "", policy]),
                    ):
                        before = other.subset(ix).decisions()
                        for metric, delta, low, high in changes(
                            before, (fp, tp), [rows[i] for i in ix]
                        ):
                            comparisons.append(
                                dict(
                                    **key,
                                    baseline=name,
                                    metric=metric,
                                    delta=delta,
                                    low=low,
                                    high=high,
                                )
                            )
                if seed == SEEDS[0] and policy == "conservative":
                    for r in diagnostic(split, base, fit):
                        shifts.append(
                            dict(
                                channel=path,
                                **{
                                    k.replace("joint_", "mlp_"): v for k, v in r.items()
                                },
                            )
                        )
            print("Scored", split, path, flush=True)
    for name, table in (
        ("nonlinear", totals),
        ("nonlinear_changes", comparisons),
        ("nonlinear_folds", groups),
        ("nonlinear_diagnostic", shifts),
    ):
        save(name, table)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

"""Check the paired experiment with PyTorch inference and rank sums."""
import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .contrastive_inputs import SETS
from .contrastive_train import METHODS
from .fusion_eval import calibrate, features, records
from .fusion_followup import conservative_limits
from .fusion_verify import dense_scores
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_verify import load_models, replay
from .verify import check

FIELDS = ("split", "channel", "event", "method", "seed", "policy")


def key(r):
    return tuple(r[k] for k in FIELDS)


def verify():
    nets = {
        (method, seed): params
        for method in ("mlp", *METHODS)
        for seed, params in load_models(method).items()
    }
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("layer7", "", "standard"): old["limits"][:, 0, 2]}
    cuts["linear", "", "preserve"] = calibrate("mulaw", "specialist", "joint")[1][
        "preserve"
    ]
    cuts["linear", "", "conservative"] = conservative_limits()
    for model, params in nets.items():
        for policy in POLICIES:
            cuts[(*model, policy)] = params[policy]
    totals = {key(r): r for r in read("contrastive")}
    groups = {(key(r), int(r["fold"])): r for r in read("contrastive_folds")}
    prior = {key(r): r for r in read("nonlinear")}
    assert len(totals) == 294 and len(groups) == 1176 and len(prior) == 90
    changes = read("contrastive_changes")
    assert len(changes) == 1008
    verify_tables(nets, cuts, SETS, totals, groups, prior, changes)


def verify_tables(nets, cuts, sets, totals, groups, prior, changes, *, extra=None):
    actual = {}
    for split, paths in sets.items():
        labels = np.array([r["label"] for r in records(split)])
        for path in paths:
            x = features(split, path)
            old = dense_scores(x, "mulaw")
            data = {("layer7", ""): old["layer7"]}
            if ("linear", "", "preserve") in cuts:
                data["linear", ""] = old["joint"]
            data.update({model: replay(x, params) for model, params in nets.items()})
            if extra is not None:
                extra(split, path, data, labels, cuts)
            for model, scores in data.items():
                for sound in np.unique(labels):
                    ref, tv = scores[:, :, labels == sound]
                    n = ref.shape[1]
                    ranks = rankdata(np.c_[ref, tv], axis=1)[:, n:]
                    auc = (ranks.sum(1) - n * (n + 1) / 2).mean() / n**2
                    order = 0.5 + 0.5 * np.sign(tv - ref).mean()
                    for policy in POLICIES if model[0] != "layer7" else ("standard",):
                        k = (split, path, sound, *model, policy)
                        cutoff = cuts[(*model, policy)]
                        fp = ref > cutoff[FOLDS, None]
                        tp = tv > cutoff[FOLDS, None]
                        actual[k] = dict(false_alarm=fp.mean(), detection=tp.mean())
                        check(
                            totals[k], **actual[k], sources=n, auc=auc, pair_order=order
                        )
                        if k in prior:
                            check(prior[k], **actual[k], auc=auc)
                        for f in range(4):
                            mask = FOLDS == f
                            check(
                                groups[k, f],
                                profiles=mask.sum(),
                                sources=n,
                                cutoff=cutoff[f],
                                fp=fp[mask][0].sum(),
                                tp=tp[mask].sum(),
                            )
            print("Verified", split, path, flush=True)
    assert prior.keys() <= actual.keys() == totals.keys()
    for r in changes:
        baseline, metric = r["baseline"], r["metric"]
        seed = "" if baseline in ("layer7", "linear") else r["seed"]
        policy = "standard" if baseline == "layer7" else r["policy"]
        before = key(r)[:3] + (baseline, seed, policy)
        check(r, delta=actual[key(r)][metric] - actual[before][metric])
    print(
        f"Verified {len(totals)} rows, {len(groups)} fold counts, {len(changes)} differences and {len(prior)} earlier results."
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

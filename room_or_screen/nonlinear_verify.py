"""Score each held-out network with PyTorch and check the published counts."""
import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .fusion_eval import calibrate, features, records, training_labels
from .fusion_followup import conservative_limits
from .fusion_verify import dense_scores
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_inputs import PATHS
from .nonlinear_train import OUT, SEEDS, network, sound_auc
from .verify import check


@torch.no_grad()
def replay(x, fit):
    out = np.empty((2, len(FOLDS), x.shape[1]))
    for fold in range(4):
        model = network(6144).double().eval()
        for param, key in zip(
            model.parameters(), ("weight", "bias", "output", "intercept"), strict=True
        ):
            param.copy_(torch.from_numpy(fit[key][fold]))
        center = torch.from_numpy(fit["mean"][fold])
        scale = torch.from_numpy(fit["scale"][fold])

        def score(index):
            batch = np.concatenate([x[k, :, index] for k in (1, 2, 5)], axis=1)
            return model((torch.from_numpy(batch).double() - center) / scale)[
                :, 0
            ].numpy()

        out[0, FOLDS == fold] = score(0)
        for i in np.flatnonzero(FOLDS == fold):
            out[1, i] = score(i + 1)
    return out


def load_models(method="mlp"):
    models = {}
    rows = read("nonlinear_training" if method == "mlp" else f"{method}_training")
    assert len(rows) == 48
    for seed in SEEDS:
        with np.load(OUT / f"{method}-{seed}.npz") as fit:
            models[str(seed)] = p = dict(fit)
        np.testing.assert_array_equal(
            p["conservative"], conservative_limits(p["validation"])
        )
        for f in range(4):
            choices = [
                r for r in rows if int(r["seed"]) == seed and int(r["fold"]) == f
            ]
            winner = max(
                choices,
                key=lambda r: min(float(r["gunshot_auc"]), float(r["scream_auc"])),
            )
            assert [r for r in choices if int(r["selected"])] == [winner]
            a, b = sound_auc(p["validation"][f], training_labels())
            check(winner, epoch=p["epochs"][f], gunshot_auc=a, scream_auc=b)
    return models


def verify_shifts(split, path, scores, cuts, labels):
    rows = [
        r
        for r in read("nonlinear_diagnostic")
        if (r["split"], r["channel"]) == (split, path)
    ]
    assert len(rows) == 2 and {r["event"] for r in rows} == set(labels)
    old = scores["layer7"] > cuts["", "standard"][FOLDS, None]
    seed = str(SEEDS[0])
    margins = scores[seed] - cuts[seed, "conservative"][FOLDS, None]
    maxima = []
    for r in rows:
        mask = labels == r["event"]
        n = int(old[1][:, mask].sum())
        maxima.append(np.sort(margins[1][:, mask].ravel())[-n])
    shift = min(maxima)
    for r in rows:
        mask = labels == r["event"]
        count = int(old[0][:, mask].sum())
        check(
            r,
            test_label_shift=shift,
            must_exceed_for_fewer_fp=np.sort(margins[0][:, mask].ravel())[-count],
            layer7_fp=old[0][:, mask].mean(),
            mlp_fp=(margins[0][:, mask] >= shift).mean(),
            layer7_detection=old[1][:, mask].mean(),
            mlp_detection=(margins[1][:, mask] >= shift).mean(),
        )


def verify():
    models = load_models()
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("", "standard"): old["limits"][:, 0, 2]}
    cuts["", "preserve"] = calibrate("mulaw", "specialist", "joint")[1]["preserve"]
    cuts["", "conservative"] = conservative_limits()
    for seed, fit in models.items():
        for p in ("preserve", "conservative"):
            cuts[seed, p] = fit[p]
    fields = ("split", "channel", "event", "method", "seed", "policy")

    def key(row):
        return tuple(row[k] for k in fields)

    totals = read("nonlinear")
    groups = {(key(r), int(r["fold"])): r for r in read("nonlinear_folds")}
    assert len(totals) == len({key(r) for r in totals}) == 90 and len(groups) == 360
    rates = {}
    for split, paths in PATHS.items():
        labels = np.array([r["label"] for r in records(split)])
        for path in paths:
            x = features(split, path)
            old = dense_scores(x, "mulaw")
            scores = {"layer7": old["layer7"], "linear": old["joint"]}
            scores.update({seed: replay(x, fit) for seed, fit in models.items()})
            verify_shifts(split, path, scores, cuts, labels)
            for r in totals:
                if (r["split"], r["channel"]) != (split, path):
                    continue
                k = key(r)
                ref, tv = scores[r["seed"] or r["method"]][:, :, labels == r["event"]]
                n = ref.shape[1]
                threshold = cuts[r["seed"], r["policy"]]
                fp, tp = ref > threshold[FOLDS, None], tv > threshold[FOLDS, None]
                ranks = rankdata(np.c_[ref, tv], axis=1)[:, n:]
                auc = (ranks.sum(1) - n * (n + 1) / 2).mean() / n**2
                rates[k] = dict(false_alarm=fp.mean(), detection=tp.mean())
                check(r, sources=n, auc=auc, **rates[k])
                for fold in range(4):
                    ix = FOLDS == fold
                    check(
                        groups[k, fold],
                        cutoff=threshold[fold],
                        profiles=ix.sum(),
                        sources=n,
                        fp=fp[ix][0].sum(),
                        tp=tp[ix].sum(),
                    )
    changes = read("nonlinear_changes")
    assert len(changes) == 240
    for r in changes:
        baseline = r["baseline"]
        before = key(r)[:3] + (
            baseline,
            "",
            "standard" if baseline == "layer7" else r["policy"],
        )
        metric = r["metric"]
        check(r, delta=rates[key(r)][metric] - rates[before][metric])
    print("Verified 90 rates and rankings, 360 group rows and 240 paired differences.")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

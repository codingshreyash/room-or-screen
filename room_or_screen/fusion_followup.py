"""Second G.711 check with a more conservative cutoff from training speakers."""
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .evaluate import changes, save
from .fusion_eval import (
    SOUNDS,
    features,
    predictions,
    records,
    shared_cutoff,
    training_labels,
)
from .fusion_train import OUT
from .layer_eval import FOLDS
from .layer_train import checkpoint


def conservative_limits(candidate=None):
    groups = table("train")
    source = {r["source"]: r for r in table("sources")}
    speakers = np.asarray([source[g["source"]]["speaker"] for g in groups])
    ids = np.unique(speakers)
    rows = [np.flatnonzero(speakers == s) for s in ids]
    labels = training_labels()
    with np.load(checkpoint("mulaw", 7)) as old:
        baseline = old["validation"][:, 0]
        cutoff = old["limits"][:, 0, 2]
    if candidate is None:
        with np.load(OUT / "mulaw.npz") as joint:
            candidate = joint["joint_validation"][:, 0]
    assert candidate.shape == baseline.shape
    rng = np.random.default_rng(237)
    draws = rng.integers(len(ids), size=(4000, len(ids)))
    limits = []
    for draw in draws:
        ix = np.concatenate([rows[j] for j in draw])
        limits.append(
            [
                shared_cutoff(b[ix], c[ix], labels[ix], t)
                for b, c, t in zip(baseline, candidate, cutoff, strict=True)
            ]
        )
    return np.quantile(limits, 0.10, axis=0)


def g711(split):
    x = features(split, "mulaw")
    models = {
        (name, policy): m for name, policy, m in predictions(x, "mulaw", "specialist")
    }
    return models["layer7", "standard"], models["joint", "preserve"]


def diagnostic(split, baseline, joint, *, rows=None):
    """Use test labels to ask whether one common shift can preserve both counts."""
    if rows is None:
        rows = records(split)
    targets = {}
    limits = []
    for sound in SOUNDS:
        ix = [i for i, r in enumerate(rows) if r["label"] == sound]
        fp, tp = baseline.subset(ix).decisions()
        targets[sound] = ix, fp, tp
        scores = (joint.tv[:, ix] - joint.cutoff).ravel()
        n = int(tp.sum())
        if n:
            limits.append(np.partition(scores, -n)[-n])
    shift = min(limits)
    for sound, (ix, fp, tp) in targets.items():
        ref = (joint.ref[:, ix] - joint.cutoff).ravel()
        new_fp = ref >= shift
        # A smaller false alarm count needs a shift strictly above this score.
        count = int(fp.sum())
        floor = np.partition(ref, -count)[-count] if count else np.inf
        new_tp = joint.tv[:, ix] - joint.cutoff >= shift
        assert new_tp.sum() >= tp.sum()
        yield dict(
            split=split,
            event=sound,
            test_label_shift=shift,
            must_exceed_for_fewer_fp=floor,
            layer7_fp=fp.mean(),
            joint_fp=new_fp.mean(),
            layer7_detection=tp.mean(),
            joint_detection=new_tp.mean(),
        )


def run():
    rows = records("second")
    baseline, shared = g711("second")
    limits = conservative_limits()
    safe = replace(shared, cutoff=limits[FOLDS, None])
    out = []
    groups = []
    for sound in SOUNDS:
        ix = [i for i, r in enumerate(rows) if r["label"] == sound]
        before = baseline.subset(ix).decisions()
        for rule, model in (("preserve", shared), ("conservative", safe)):
            after = model.subset(ix).decisions()
            for k, (metric, d, lo, hi) in enumerate(
                changes(before, after, [rows[i] for i in ix])
            ):
                out.append(
                    dict(
                        event=sound,
                        policy=rule,
                        metric=metric,
                        sources=len(ix),
                        layer7=before[k].mean(),
                        joint=after[k].mean(),
                        delta=d,
                        low=lo,
                        high=hi,
                    )
                )
            for f in range(4):
                mask = FOLDS == f
                groups.append(
                    dict(
                        event=sound,
                        policy=rule,
                        fold=f,
                        profiles=int(mask.sum()),
                        sources=len(ix),
                        cutoff=model.cutoff[mask][0, 0],
                        baseline_fp=int(before[0][mask][0].sum()),
                        fp=int(after[0][mask][0].sum()),
                        baseline_tp=int(before[1][mask].sum()),
                        tp=int(after[1][mask].sum()),
                    )
                )
    save("fusion_second", out)
    save("fusion_second_folds", groups)
    # These retrospective shifts never enter a fitted model or a fixed decision.
    save(
        "fusion_diagnostic",
        [
            *diagnostic("confirm", *g711("confirm")),
            *diagnostic("second", baseline, shared),
        ],
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

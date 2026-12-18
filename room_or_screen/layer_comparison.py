"""Paired checks for the layers selected on the original clips."""
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import PROFILES, changes, save, stimulus_rows, weights
from .layer_eval import FOLDS, event_indices, load_features, predict, select
from .layer_train import DIRECTORY


def matched_difference(baseline, candidate, speakers):
    """Re-match detection in each paired speaker and brand bootstrap draw."""
    old_fp, old_tp = baseline.decisions()
    tv = (candidate.tv - candidate.cutoff).ravel()
    ref = (candidate.ref - candidate.cutoff).ravel()
    order = np.argsort(-tv)
    rng = np.random.default_rng(931)
    sw = weights(speakers, rng)
    bw = weights([p["brand"] for p in PROFILES], rng)
    samples = []
    # A repeat of a speaker or brand must repeat all its scores. Keep each
    # block small enough to bound memory for 5,280 clip/profile combinations.
    for start in range(0, len(sw), 64):
        stop = start + 64
        counts = (bw[start:stop, :, None] * sw[start:stop, None, :]).reshape(
            -1, tv.size
        )
        target = counts @ old_tp.ravel()
        totals = np.cumsum(counts[:, order], axis=1)
        idx = np.argmax(totals >= target[:, None] - 1e-10, axis=1)
        cut = tv[order[idx]]
        after = np.sum(counts * (ref[None, :] >= cut[:, None]), axis=1)
        samples.extend(after - counts @ old_fp.ravel())
    cutoff = tv[order[int(old_tp.sum()) - 1]]
    fp = (ref >= cutoff).mean()
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return fp, lo, hi


def early_layers(split, path, recipe):
    """Exploratory paired changes. No correction for selecting from six layers."""
    x = load_features(split, path)
    rows = stimulus_rows(split)
    reference = predict(x, path, recipe, 7)
    indices = event_indices(split)
    for layer in range(1, 7):
        candidate = predict(x, path, recipe, layer)
        for event, ix in indices.items():
            base = reference.subset(ix).decisions()
            new = candidate.subset(ix).decisions()
            record = dict(
                split=split, channel=path, event=event, training=recipe, layer=layer
            )
            for name, d, low, high in changes(base, new, [rows[i] for i in ix]):
                record.update(
                    {name + "_change": d, name + "_low": low, name + "_high": high}
                )
            record["groups_improved"] = sum(
                new[0][FOLDS == f].sum() < base[0][FOLDS == f].sum()
                and new[1][FOLDS == f].sum() >= base[1][FOLDS == f].sum()
                for f in range(4)
            )
            yield record


def compare(selected, validation):
    deltas, groups = [], []
    for pick in selected:
        path, recipe, layer = pick["channel"], pick["training"], pick["layer"]
        for split in ("test", "fresh", "check"):
            features = load_features(split, path)
            rows = stimulus_rows(split)
            early = predict(features, path, recipe, layer)
            calibrated = replace(early, cutoff=validation[path][layer - 1, FOLDS, None])
            old = predict(features, path, recipe, 7)
            clean = predict(features, path, "clean", 7)
            for event, ix in event_indices(split).items():
                common = dict(
                    split=split, channel=path, event=event, training=recipe, layer=layer
                )
                subset = [rows[i] for i in ix]
                for policy, before, after in (
                    ("same_recipe", old, early),
                    ("train_match", clean, calibrated),
                ):
                    a, b = before.subset(ix), after.subset(ix)
                    first, last = a.decisions(), b.decisions()
                    for j, (metric, delta, lo, hi) in enumerate(
                        changes(first, last, subset)
                    ):
                        deltas.append(
                            dict(
                                **common,
                                comparison=policy,
                                metric=metric,
                                layer7=first[j].mean(),
                                earlier=last[j].mean(),
                                difference=delta,
                                low=lo,
                                high=hi,
                            )
                        )
                    for group in range(4):
                        mask = FOLDS == group
                        groups.append(
                            dict(
                                **common,
                                comparison=policy,
                                fold=group,
                                layer7_fp=first[0][mask].mean(),
                                earlier_fp=last[0][mask].mean(),
                                layer7_detection=first[1][mask].mean(),
                                earlier_detection=last[1][mask].mean(),
                            )
                        )
                # The filter comparison uses the clean target. G.711 uses
                # the same specialist recipe for both layers.
                base = (clean if path == "band" else old).subset(ix)
                fp, lo, hi = matched_difference(
                    base, early.subset(ix), [r["speaker"] for r in subset]
                )
                prev = base.decisions()[0].mean()
                deltas.append(
                    dict(
                        **common,
                        comparison="test_matched",
                        metric="false_alarm",
                        layer7=prev,
                        earlier=fp,
                        difference=fp - prev,
                        low=lo,
                        high=hi,
                    )
                )
    save("layer_changes", deltas)
    save("layer_folds", groups)
    save(
        "early_layers",
        [
            r
            for s in ("test", "fresh", "check")
            for channel, recipe in [
                ("band", "mixed"),
                ("mulaw", "mixed"),
                ("mulaw", "specialist"),
            ]
            for r in early_layers(s, channel, recipe)
        ],
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1), np.load(
        DIRECTORY / "training_cutoffs.npz"
    ) as data:
        compare(select(), data)

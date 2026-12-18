"""Test sound-specific pooling on the same held-out TVs and telephone codecs."""
from collections import defaultdict

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .attention_eval import readouts
from .contrastive_eval import report
from .cue_eval import retrospective
from .evaluate import save
from .fusion_eval import SOUNDS, features, records
from .fusion_train import LAYERS
from .hybrid_train import CONTROLS, STRENGTHS
from .layer_eval import FOLDS, Predictions, predict
from .nonlinear_eval import POLICIES
from .nonlinear_train import OUT, SEEDS
from .separate_eval import SETS, combine, pooled_rates
from .separate_limits import matched_rates
from .temporal_eval import brand_rates, convolve, load_frames, projected_blocks

BASE = "pointwise"
FITTED = (*CONTROLS, *STRENGTHS)
METHODS = (*FITTED, *(name + "_known" for name in STRENGTHS))
FLIP = ("hybrid", "hybrid_known")


def route_clips(x, params):
    """Classify each variant separately with its own held-out brand model."""
    scores = np.full((2, len(FOLDS), x.shape[1]), np.nan)
    for f in range(4):
        group = np.flatnonzero(FOLDS == f)
        cols = np.r_[0, group + 1]
        for i in range(0, x.shape[1], 32):
            ix = slice(i, i + 32)
            data = np.concatenate([x[k - 1, ix][:, cols] for k in LAYERS], axis=-1)
            values = data @ params["route_weight"][f] + params["route_bias"][f]
            scores[0, group, ix] = values[:, 0]
            scores[1, group, ix] = values[:, 1:].T
    assert np.isfinite(scores).all()
    return scores > 0


def pool_scores(h, params, strength):
    """Compute the two possible replay scores before choosing a sound."""
    y = np.maximum(convolve(h, params, "first"), 0)
    z = np.maximum(h + convolve(y, params, "second"), 0)
    change = np.maximum(np.diff(z, axis=1), 0)
    energy = np.pad(np.sum(change**2, axis=-1), ((0, 0), (1, 0)))
    total = energy.sum(axis=1, keepdims=True)
    energy[total[:, 0] == 0] = 1
    gun = (
        strength * energy / energy.sum(axis=1, keepdims=True)
        + (1 - strength) / z.shape[1]
    )
    a = np.tanh(z @ params["attention.0.weight"].T + params["attention.0.bias"])
    scream = softmax(a @ params["attention.2.weight"].T, axis=1)

    def score(w):
        mean = (w * z).sum(1)
        std = np.sqrt((w * (z - mean[:, None]) ** 2).sum(1))
        p = np.concatenate((mean, std), axis=-1)
        return p @ params["output.weight"][0] + params["output.bias"][0]

    return score(gun[..., None]), score(scream)


def score_frames(frames, nets, gunshot):
    """Score with predicted sound types. Keep both paths for a separate label check."""
    shape = (2, len(FOLDS), len(frames))
    assert gunshot.shape == shape
    arrays = defaultdict(lambda: np.full(shape, np.nan))
    for ix, group, (name, seed), params, h in projected_blocks(frames, nets):
        z = h.reshape(-1, h.shape[-2], h.shape[-1])
        if name in STRENGTHS:
            scores = pool_scores(z, params, STRENGTHS[name])
        else:
            scores = (readouts(z, params)[""],)
        for branch, values in enumerate(scores):
            y = values.reshape(*h.shape[:2])
            out = arrays[name, seed, branch]
            out[0, group, ix] = y[:, 0]
            out[1, group, ix] = y[:, 1:].T
    assert all(np.isfinite(x).all() for x in arrays.values())
    actual, both = {}, {}
    for name, seed in nets:
        a = arrays[name, seed, 0]
        if name in STRENGTHS:
            b = arrays[name, seed, 1]
            actual[name, seed] = np.where(gunshot, a, b)
            both[name, seed] = (a, b)
        else:
            actual[name, seed] = a
    return actual, both


def fit_predictions(split, path, nets, rows):
    x = features(split, path)
    gunshot = route_clips(x, nets["hybrid", SEEDS[0]])
    scores, both = score_frames(load_frames(split, path), nets, gunshot)
    fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
    # Only the explicitly marked diagnostic gets the correct sound at test time.
    known = np.array([r["label"] == "Gunshot" for r in rows])
    for (name, seed), (a, b) in both.items():
        scores[name + "_known", seed] = np.where(known, a, b)
    for (name, seed), values in scores.items():
        p = nets[name.removesuffix("_known"), seed]
        for policy in POLICIES:
            fits[name, seed, policy] = Predictions(*values, p[policy][FOLDS, None])
    return fits, gunshot


def routing_rows(path, routes, rows):
    for event in SOUNDS:
        ix = np.array([r["label"] == event for r in rows])
        for j, kind in enumerate(("reference", "replay")):
            correct = routes[j][:, ix] == (event == "Gunshot")
            yield dict(
                channel=path,
                event=event,
                kind=kind,
                sources=ix.sum(),
                comparisons=correct.size,
                correct=correct.sum(),
                accuracy=correct.mean(),
            )


def evaluate():
    nets = {}
    for method in FITTED:
        for seed in SEEDS:
            with np.load(OUT / f"{method}-{seed}.npz") as saved:
                nets[method, seed] = dict(saved)
    totals, groups, pooled, brands, routing = [], [], [], [], []
    for path in ("mulaw", "amr"):
        parts = defaultdict(list)
        rows, routes = [], []
        for split, paths in SETS.items():
            if path not in paths:
                continue
            batch = records(split)
            fits, gunshot = fit_predictions(split, path, nets, batch)
            routes.append(gunshot)
            report(split, path, fits, (), (), totals, groups, [])
            rows.extend(batch)
            for key, value in fits.items():
                parts[key].append(value)
        joined = {k: combine(v) for k, v in parts.items()}
        if path == "mulaw":
            save(
                "hybrid_diagnostic",
                list(
                    retrospective("pooled", joined, STRENGTHS, rows=rows, baseline=BASE)
                ),
            )
        selected = {
            (m, s): v
            for (m, s, p), v in joined.items()
            if p == "preserve" and m in (BASE, *STRENGTHS)
        }
        save(
            "hybrid_sound_limits" if path == "mulaw" else "hybrid_amr_sound_limits",
            list(matched_rates(selected, [r["label"] for r in rows], anchor=BASE)),
        )
        brands.extend(brand_rates(path, joined, rows, methods=METHODS, flip_pair=FLIP))
        pooled.extend(pooled_rates(path, joined, rows, baseline=BASE))
        routing.extend(routing_rows(path, np.concatenate(routes, axis=2), rows))
        save("hybrid_pooled", pooled)
        save("hybrid_routing", routing)
        print("Pooled", path, len(rows), "events", flush=True)
    save("hybrid_brands", brands)
    save("hybrid", totals)
    save("hybrid_folds", groups)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

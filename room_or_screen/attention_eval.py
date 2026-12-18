"""Compare learned and equal frame weights on matched, held-out TV profiles."""
from collections import defaultdict

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .contrastive_eval import report
from .cue_eval import retrospective
from .evaluate import save
from .fusion_eval import SOUNDS, features, records
from .layer_eval import FOLDS, Predictions, predict
from .nonlinear_eval import POLICIES, neural_models
from .nonlinear_train import OUT, SEEDS
from .separate_eval import SETS, combine, pooled_rates
from .separate_limits import matched_rates
from .temporal_eval import brand_rates, convolve, load_frames, projected_blocks
from .temporal_train import ATTENTION, KERNELS

BASE = "pointwise"
FRAMES = (*KERNELS, *ATTENTION)
METHODS = ("contrastive", *FRAMES, *(m + "_equal" for m in ATTENTION))
FLIP = ("attention", "attention_equal")


def readouts(h, params):
    """Pool across time, never across separate clips or TV variants."""
    y = np.maximum(convolve(h, params, "first"), 0)
    z = np.maximum(h + convolve(y, params, "second"), 0)
    output = params["output.weight"][0]
    bias = params["output.bias"][0]
    flat = np.concatenate([z.mean(1), z.std(1)], axis=-1) @ output + bias
    if "attention.0.weight" not in params:
        return {"": flat}
    hidden = np.tanh(z @ params["attention.0.weight"].T + params["attention.0.bias"])
    w = softmax(hidden @ params["attention.2.weight"].T, axis=1)
    mu = (z * w).sum(1)
    var = (w * (z - mu[:, None]) ** 2).sum(1)
    pooled = np.concatenate([mu, np.sqrt(var)], axis=1)
    return {
        "": pooled @ output + bias,
        "_equal": flat,
        "_effective": (1 / (w * w).sum(1)).mean(1),
        "_peak": w.max(1).mean(1),
    }


def score_frames(frames, nets):
    arrays = defaultdict(lambda: np.full((2, len(FOLDS), len(frames)), np.nan))
    for ix, group, (name, seed), params, h in projected_blocks(frames, nets):
        for suffix, values in readouts(h.reshape(-1, 26, h.shape[-1]), params).items():
            y = values.reshape(*h.shape[:2])
            out = arrays[name + suffix, seed]
            out[0, group, ix] = y[:, 0]
            out[1, group, ix] = y[:, 1:].T
    assert all(np.isfinite(x).all() for x in arrays.values())
    return arrays


def weight_rows(path, metrics, fits, rows):
    for name in ATTENTION:
        for seed in SEEDS:
            effective, peak = (
                np.concatenate(metrics[name + s, seed], axis=2)
                for s in ("_effective", "_peak")
            )
            normal = fits[name, seed, "preserve"].decisions()
            equal = fits[name + "_equal", seed, "preserve"].decisions()
            for sound in SOUNDS:
                ix = np.array([r["label"] == sound for r in rows])
                for j, kind in enumerate(("reference", "replay")):
                    yield dict(
                        channel=path,
                        event=sound,
                        method=name,
                        seed=seed,
                        kind=kind,
                        effective_frames=effective[j][:, ix].mean(),
                        peak_weight=peak[j][:, ix].mean(),
                        decision_flip=(normal[j][:, ix] != equal[j][:, ix]).mean(),
                    )


def fit_predictions(split, path, nets, metrics):
    x = features(split, path)
    fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
    fits.update({(m, s, p): f for m, s, p, f in neural_models(x, "contrastive")})
    for (name, seed), values in score_frames(load_frames(split, path), nets).items():
        if name.endswith(("_effective", "_peak")):
            metrics[name, seed].append(values)
            continue
        params = nets[name.removesuffix("_equal"), seed]
        for policy in POLICIES:
            fits[name, seed, policy] = Predictions(*values, params[policy][FOLDS, None])
    return fits


def evaluate():
    nets = {}
    for method in FRAMES:
        for seed in SEEDS:
            with np.load(OUT / f"{method}-{seed}.npz") as saved:
                nets[method, seed] = dict(saved)
    totals, groups, pooled, brands, weights = [], [], [], [], []
    for path in ("mulaw", "amr"):
        parts, metrics = defaultdict(list), defaultdict(list)
        rows = []
        for split, paths in SETS.items():
            if path not in paths:
                continue
            fits = fit_predictions(split, path, nets, metrics)
            report(split, path, fits, (), (), totals, groups, [])
            rows.extend(records(split))
            for key, value in fits.items():
                parts[key].append(value)
        joined = {k: combine(v) for k, v in parts.items()}
        if path == "mulaw":
            save(
                "attention_diagnostic",
                list(
                    retrospective("pooled", joined, ATTENTION, rows=rows, baseline=BASE)
                ),
            )
            selected = {
                (m, s): v
                for (m, s, p), v in joined.items()
                if p == "preserve" and m in (BASE, *ATTENTION)
            }
            save(
                "attention_sound_limits",
                list(matched_rates(selected, [r["label"] for r in rows], anchor=BASE)),
            )
        brands.extend(brand_rates(path, joined, rows, methods=METHODS, flip_pair=FLIP))
        pooled.extend(pooled_rates(path, joined, rows, baseline=BASE))
        weights.extend(weight_rows(path, metrics, joined, rows))
        save("attention_pooled", pooled)
        save("attention_weights", weights)
        print("Pooled", path, len(rows), "events", flush=True)
    save("attention_brands", brands)
    save("attention", totals)
    save("attention_folds", groups)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

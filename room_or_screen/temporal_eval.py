"""Score the ordered CNN and its controls on held-out TV brands."""
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .contrastive_eval import report
from .cue_eval import retrospective
from .evaluate import PROFILES, save
from .fusion_eval import SOUNDS, features, records
from .layer_eval import FOLDS, Predictions, predict
from .nonlinear_eval import POLICIES, neural_models
from .nonlinear_train import OUT, SEEDS
from .separate_eval import SETS, combine, pooled_rates
from .separate_limits import matched_rates
from .temporal_inputs import DIM, frame_file
from .temporal_train import KERNELS

BASELINES = ("contrastive", "g50s10")
CANDIDATES = (*KERNELS, "shuffled")


def load_frames(split, path):
    frames = np.load(frame_file(split, path), mmap_mode="r")
    n = len(records(split))
    assert frames.shape == (n * (1 + len(FOLDS)), 26, DIM)
    return frames.reshape(n, 1 + len(FOLDS), 26, DIM)


def permutations(split, count):
    # One order per event, identical for the reference, all TVs and both codecs.
    rng = np.random.default_rng(628 + list(SETS).index(split))
    return np.stack([rng.permutation(26) for _ in range(count)])


def convolve(x, params, name):
    weight = params[name + ".weight"]
    width = weight.shape[-1]
    padded = np.pad(x, ((0, 0), (width // 2, width // 2), (0, 0)))
    out = np.broadcast_to(params[name + ".bias"], x.shape).copy()
    for j in range(width):
        out += padded[:, j : j + x.shape[1]] @ weight[:, :, j].T.copy()
    return out


def readout(h, params):
    hidden = np.maximum(convolve(h, params, "first"), 0)
    z = np.maximum(h + convolve(hidden, params, "second"), 0)
    pooled = np.concatenate([z.mean(1), z.std(1)], axis=-1)
    return pooled @ params["output.weight"][0] + params["output.bias"][0]


def projected_blocks(x, nets):
    """Read a few events at a time and project only the held-out TV profiles."""
    keys = list(nets)
    projections = []
    for fold in range(4):
        models = {
            key: {
                k: v[fold].astype(float)
                for k, v in params.items()
                if k in ("mean", "scale") or "." in k
            }
            for key, params in nets.items()
        }
        ref = models[keys[0]]
        for p in models.values():
            for field in ("mean", "scale"):
                np.testing.assert_array_equal(p[field], ref[field])
        w = np.concatenate([p["project.weight"] for p in models.values()])
        bias = np.concatenate([p["project.bias"] for p in models.values()])
        group = np.flatnonzero(FOLDS == fold)
        cols = np.r_[0, 1 + group]
        projections.append((models, ref, w, bias, group, cols))
    # Keep the four accesses to each group of clips next to each other on disk.
    for i in range(0, len(x), 8):
        ix = slice(i, i + 8)
        for models, ref, w, bias, group, cols in projections:
            raw = np.ascontiguousarray(x[ix][:, cols], dtype=np.float64)
            raw -= ref["mean"]
            raw /= ref["scale"]
            projected = raw.reshape(-1, raw.shape[-1]) @ w.T
            np.maximum(projected + bias, 0, out=projected)
            for key, block in zip(
                keys, np.split(projected, len(keys), axis=1), strict=True
            ):
                h = np.ascontiguousarray(block).reshape(len(raw), len(cols), 26, -1)
                yield ix, group, key, models[key], h


def frame_scores(x, nets, order):
    """Project each block once for all seeds, then apply each filter separately."""
    keys = list(nets)
    scores = {
        (name, seed): np.full((2, len(FOLDS), len(x)), np.nan)
        for name, seed in [
            *keys,
            *(("shuffled", s) for m, s in keys if m == "temporal"),
        ]
    }
    for ix, group, key, params, h in projected_blocks(x, nets):
        variants = {key: h}
        if key[0] == "temporal":
            variants["shuffled", key[1]] = np.take_along_axis(
                h, order[ix, None, :, None], axis=2
            )
        for model, frames in variants.items():
            values = readout(frames.reshape(-1, 26, h.shape[-1]), params)
            y = values.reshape(*h.shape[:2])
            scores[model][0, group, ix] = y[:, 0]
            scores[model][1, group, ix] = y[:, 1:].T
    assert all(np.isfinite(a).all() for a in scores.values())
    return scores


def fit_predictions(split, path, nets):
    x = features(split, path)
    fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
    for method in BASELINES:
        fits.update({(m, s, p): v for m, s, p, v in neural_models(x, method)})
    frames = load_frames(split, path)
    data = frame_scores(frames, nets, permutations(split, len(frames)))
    for (method, seed), (ref, tv) in data.items():
        params = nets["temporal" if method == "shuffled" else method, seed]
        for policy in POLICIES:
            fits[method, seed, policy] = Predictions(
                ref, tv, params[policy][FOLDS, None]
            )
    return fits


def brand_rates(
    path,
    fits,
    rows,
    *,
    methods=(*BASELINES, *CANDIDATES),
    flip_pair=("temporal", "shuffled"),
):
    """Preserve cutoff rates by brand and rank clips within each TV profile."""
    brands = np.array([r["brand"] for r in PROFILES])
    for event in SOUNDS:
        ix = [i for i, r in enumerate(rows) if r["label"] == event]
        for seed in SEEDS:
            metrics = {}
            for name in methods:
                p = fits[name, seed, "preserve"].subset(ix)
                fp, tp = p.decisions()
                metrics[name + "_fp"] = fp.mean(1)
                metrics[name + "_detection"] = tp.mean(1)
                # Count reference scores below each replay score. Split ties evenly.
                auc = []
                for ref, tv in zip(p.ref, p.tv, strict=True):
                    ordered = np.sort(ref)
                    ranks = np.searchsorted(ordered, tv) + np.searchsorted(
                        ordered, tv, side="right"
                    )
                    auc.append(ranks.mean() / (2 * len(ref)))
                metrics[name + "_auc"] = np.array(auc)
            first = fits[flip_pair[0], seed, "preserve"].subset(ix).decisions()
            second = fits[flip_pair[1], seed, "preserve"].subset(ix).decisions()
            for kind, a, b in zip(("reference", "replay"), first, second, strict=True):
                metrics[kind + "_flip"] = (a != b).mean(1)
            for brand in np.unique(brands):
                mask = brands == brand
                yield dict(
                    channel=path,
                    event=event,
                    seed=seed,
                    brand=brand,
                    profiles=mask.sum(),
                    **{name: values[mask].mean() for name, values in metrics.items()},
                )


def evaluate():
    nets = {}
    for method in KERNELS:
        for seed in SEEDS:
            with np.load(OUT / f"{method}-{seed}.npz") as saved:
                nets[method, seed] = dict(saved)
    totals, groups, pooled, brands = [], [], [], []
    for path in ("mulaw", "amr"):
        parts = defaultdict(list)
        rows = []
        for split, paths in SETS.items():
            if path not in paths:
                continue
            fits = fit_predictions(split, path, nets)
            report(split, path, fits, (), (), totals, groups, [])
            rows.extend(records(split))
            for key, value in fits.items():
                parts[key].append(value)
        joined = {k: combine(v) for k, v in parts.items()}
        if path == "mulaw":
            save(
                "temporal_diagnostic",
                list(retrospective("pooled", joined, CANDIDATES, rows=rows)),
            )
            selected = {(m, s): v for (m, s, p), v in joined.items() if p == "preserve"}
            save(
                "temporal_sound_limits",
                list(matched_rates(selected, [r["label"] for r in rows])),
            )
        brands.extend(brand_rates(path, joined, rows))
        pooled.extend(pooled_rates(path, joined, rows))
        save("temporal_pooled", pooled)
        print("Pooled", path, len(rows), "events", flush=True)
    save("temporal_brands", brands)
    save("temporal", totals)
    save("temporal_folds", groups)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

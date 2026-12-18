"""Recompute attention, replay decisions and weight concentration in PyTorch."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .attention_eval import BASE, FLIP, FRAMES, METHODS
from .contrastive_verify import key, verify_tables
from .fusion_eval import records, training_labels
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_verify import load_models
from .separate_eval import SETS
from .separate_verify import verify_pool
from .temporal_eval import load_frames
from .temporal_train import ATTENTION, weighted_stats
from .temporal_verify import native_projections, verify_brands, verify_scales
from .verify import check


@torch.no_grad()
def score_native(x, nets):
    arrays = defaultdict(lambda: np.full((2, len(FOLDS), len(x)), np.nan))
    for idx, group, (name, seed), model, h in native_projections(x, nets):
        h = h.transpose(1, 2)
        z = torch.relu(h + model.second(torch.relu(model.first(h)))).transpose(1, 2)
        flat = model.output(torch.cat((z.mean(1), z.std(1, correction=0)), dim=1))
        outputs = {"": flat}
        if model.attention is not None:
            w = model.attention(z).softmax(1)
            outputs = {
                "": model.output(weighted_stats(z, w)),
                "_equal": flat,
                "_effective": torch.linalg.vector_norm(w, dim=1).pow(-2).mean(1),
                "_peak": w.amax(1).mean(1),
            }
        for suffix, y in outputs.items():
            values = y.reshape(-1, len(group) + 1).numpy()
            out = arrays[name + suffix, seed]
            out[0, group, idx] = values[:, 0]
            out[1, group, idx] = values[:, 1:].T
    assert all(np.isfinite(x).all() for x in arrays.values())
    return arrays


def check_weights(path, parts, metrics, cuts):
    rows = [r for r in read("attention_weights") if r["channel"] == path]
    assert len(rows) == 24
    for r in rows:
        m, s = r["method"], r["seed"]
        cut = cuts[m, s, "preserve"][FOLDS, None]
        which = int(r["kind"] == "replay")
        n, totals = 0, np.zeros(3)
        for split, data in parts.items():
            mask = np.array([a["label"] == r["event"] for a in records(split)])
            normal = data[m, s][which] > cut
            flat = data[m + "_equal", s][which] > cut
            values = [
                metrics[split][m + suffix, s][which]
                for suffix in ("_effective", "_peak")
            ]
            totals += [a[:, mask].sum() for a in (*values, normal != flat)]
            n += mask.sum() * len(FOLDS)
        eff, peak, changes = totals / n
        check(r, effective_frames=eff, peak_weight=peak, decision_flip=changes)


def verify(scoring=None):
    nets, cnn, cuts = {}, {}, {}
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts["layer7", "", "standard"] = old["limits"][:, 0, 2]
        old_scores = old["validation"][:, 0]
    labels = training_labels()
    for name in ("contrastive", *FRAMES):
        for seed, p in load_models(name).items():
            target = cnn if name in FRAMES else nets
            target[name, seed] = p
            for policy in POLICIES:
                cuts[name, seed, policy] = p[policy]
                if name in ATTENTION:
                    cuts[name + "_equal", seed, policy] = p[policy]
            for f in range(4):
                for sound in np.unique(labels):
                    mask = labels == sound
                    needed = (
                        old_scores[f, mask, 1:] > cuts["layer7", "", "standard"][f]
                    ).sum()
                    assert (
                        p["validation"][f, mask, 1:] > p["preserve"][f]
                    ).sum() >= needed
        print("Checked training", name, flush=True)
    verify_scales(cnn)
    # Keep only per-clip numbers in memory. Never share scores between the
    # independent PyTorch and NumPy implementations.
    predictions = {}
    for path in ("mulaw", "amr"):
        for split, paths in SETS.items():
            if path in paths:
                predictions[split, path] = score_native(load_frames(split, path), cnn)
                print("Recomputed", split, path, flush=True)
    if scoring is not None:
        scoring.result()
    totals = {key(r): r for r in read("attention")}
    groups = {(key(r), int(r["fold"])): r for r in read("attention_folds")}
    prior = {
        key(r): r
        for r in read("temporal")
        if r["method"] in ("layer7", "contrastive", "pointwise", "temporal")
    }
    assert (len(totals), len(groups), len(prior)) == (1032, 4128, 456)
    collected, metrics = defaultdict(dict), defaultdict(dict)

    def add_frames(split, path, data, labels, cuts):
        results = predictions.pop((split, path))
        metrics[path][split] = {}
        for k, v in results.items():
            if k[0].endswith(("_effective", "_peak")):
                metrics[path][split][k] = v
            else:
                data[k] = v
        collected[path][split] = data

    verify_tables(nets, cuts, SETS, totals, groups, prior, [], extra=add_frames)
    for path, parts in collected.items():
        check_weights(path, parts, metrics[path], cuts)
        verify_brands(
            path,
            parts,
            cuts,
            source="attention_brands",
            methods=METHODS,
            flip_pair=FLIP,
        )
        verify_pool(
            path,
            parts,
            cuts,
            prefix="attention",
            networks=METHODS,
            methods=ATTENTION,
            baseline=BASE,
        )


def score():
    from .attention_eval import evaluate

    with threadpool_limits(limits=1):
        evaluate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Write fresh NumPy scores while checking the models",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.score:
            with ProcessPoolExecutor(1) as pool:
                verify(pool.submit(score))
        else:
            verify()

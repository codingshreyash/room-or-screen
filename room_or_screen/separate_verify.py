"""Recount pooled decisions from independent PyTorch inference."""
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .adversarial_inputs import SWAPS
from .adversarial_verify import verify_adjustments
from .contrastive_verify import key, verify_tables
from .cue_verify import verify_swaps
from .evaluate import PROFILES
from .fusion_eval import SOUNDS, records
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_verify import load_models
from .separate_eval import NETWORKS, SETS
from .separate_train import PENALTIES
from .verify import check


def draws(labels, rng):
    # Draw clusters and normalize by the number of clips or profiles sampled.
    names, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    n = len(names)
    counts = rng.multinomial(n, [1 / n] * n, size=4000)
    return inverse, counts / (counts @ sizes)[:, None]


def verify_pool(
    channel,
    parts,
    cuts,
    *,
    prefix="separate",
    networks=NETWORKS,
    methods=PENALTIES,
    baseline="contrastive",
    comparisons=(),
):
    rows = [r for r in read(prefix + "_pooled") if r["channel"] == channel]
    assert len(rows) == len(networks) * 3 * len(POLICIES) * 2
    rows.extend(comparisons)
    sources = [r for split in parts for r in records(split)]
    labels = np.array([r["label"] for r in sources])
    scores = {
        k: np.concatenate([d[k] for d in parts.values()], axis=2)
        for k in next(iter(parts.values()))
    }
    verify_adjustments(
        "pooled",
        channel,
        scores,
        labels,
        cuts,
        source=prefix + "_diagnostic",
        methods=methods,
        baseline=baseline,
    )
    for sound in SOUNDS:
        ix = labels == sound
        assert ix.sum() == (702 if channel == "mulaw" else 414)
        rng = np.random.default_rng(931)
        sp, sw = draws([r["speaker"] for r in sources if r["label"] == sound], rng)
        br, bw = draws([r["brand"] for r in PROFILES], rng)
        # Aggregate differences by speaker and brand before resampling.
        cells = (br[:, None] * sw.shape[1] + sp).ravel()
        for r in rows:
            if r["event"] != sound:
                continue
            seed, rule = r["seed"], r["policy"]

            def decision(name):
                return (
                    scores[name, seed][:, :, ix] > cuts[name, seed, rule][FOLDS, None]
                )

            after = decision(r["method"])
            delta = after.astype(int) - decision(r.get("baseline", baseline))
            check(
                r,
                sources=ix.sum(),
                comparisons=after[0].size,
                false_alarms=after[0].sum(),
                detections=after[1].sum(),
                false_alarm=after[0].mean(),
                detection=after[1].mean(),
            )
            for name, diff in zip(("false_alarm", "detection"), delta, strict=True):
                matrix = np.bincount(cells, weights=diff.ravel()).reshape(
                    bw.shape[1], sw.shape[1]
                )
                low, high = np.percentile(((bw @ matrix) * sw).sum(axis=1), [2.5, 97.5])
                check(
                    r,
                    **{
                        name + "_delta": diff.mean(),
                        name + "_low": low,
                        name + "_high": high,
                    },
                )
    print("Verified", channel, len(rows), "pooled rates and intervals", flush=True)


def verify():
    nets = {}
    for method in NETWORKS:
        for seed, params in load_models(method).items():
            nets[method, seed] = params
        print("Checked training", method, flush=True)
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("layer7", "", "standard"): old["limits"][:, 0, 2]}
    for name, params in nets.items():
        for policy in POLICIES:
            cuts[(*name, policy)] = params[policy]
    verify_swaps(nets, SWAPS, "separate_swaps")
    totals = {key(r): r for r in read("separate")}
    groups = {(key(r), int(r["fold"])): r for r in read("separate_folds")}
    prior = {key(r): r for r in read("adversarial")}
    assert (len(totals), len(groups), len(prior)) == (1320, 5280, 418)
    by_path = defaultdict(dict)

    def collect(split, path, data, labels, cuts):
        by_path[path][split] = data

    verify_tables(nets, cuts, SETS, totals, groups, prior, [], extra=collect)
    for path, parts in by_path.items():
        verify_pool(path, parts, cuts)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

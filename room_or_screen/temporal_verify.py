"""Score the saved CNNs with native PyTorch convolutions and check pooled counts."""
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata

from .contrastive_verify import key, verify_tables
from .evaluate import PROFILES
from .fusion_eval import records
from .verify import check
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_train import columns
from .nonlinear_verify import load_models
from .separate_eval import SETS
from .separate_verify import verify_pool
from .temporal_eval import BASELINES, CANDIDATES, load_frames, permutations
from .temporal_inputs import frame_file, DIM
from .temporal_train import KERNELS, TemporalCNN


def native_output(model, h):
    """Apply native convolutions on tensors with channels before time."""
    h = h.transpose(1, 2)
    z = torch.relu(h + model.second(torch.relu(model.first(h))))
    y = torch.cat((z.mean(-1), z.std(-1, correction=0)), dim=1)
    return model.output(y)[:, 0]


def native_projections(x, nets):
    """Load PyTorch models per fold and project each clip with its own fit."""
    groups = []
    for fold in range(4):
        group = np.flatnonzero(FOLDS == fold)
        cols = np.r_[0, group + 1]
        models = {}
        for (name, seed), params in nets.items():
            scores = (
                params["attention.2.weight"].shape[1]
                if "attention.2.weight" in params
                else 0
            )
            model = (
                TemporalCNN(KERNELS.get(name, 1), x.shape[-1], scores=scores)
                .double()
                .eval()
            )
            model.load_state_dict(
                {k: torch.from_numpy(params[k][fold]) for k in model.state_dict()}
            )
            models[name, seed] = model
        first = next(iter(nets.values()))
        mean = torch.from_numpy(first["mean"][fold])
        scale = torch.from_numpy(first["scale"][fold])
        groups.append((group, cols, models, mean, scale))
    for start in range(0, len(x), 8):
        idx = slice(start, start + 8)
        for group, cols, models, mean, scale in groups:
            clips = torch.from_numpy(x[idx][:, cols].copy()).double().flatten(0, 1)
            clips.sub_(mean).div_(scale)
            for (name, seed), model in models.items():
                h = torch.relu(model.project(clips))
                yield idx, group, (name, seed), model, h


@torch.no_grad()
def native_scores(x, nets, order):
    out = {}
    for idx, group, (name, seed), model, h in native_projections(x, nets):
        count = len(group) + 1
        perm = torch.as_tensor(order[idx]).repeat_interleave(count, dim=0)
        variants = [(name, h)]
        if name == "temporal":
            variants.append(("shuffled", h[torch.arange(len(h))[:, None], perm]))
        for label, inputs in variants:
            if (label, seed) not in out:
                out[label, seed] = np.full((2, len(FOLDS), len(x)), np.nan)
            y = native_output(model, inputs).view(-1, count).numpy()
            out[label, seed][0, group, idx] = y[:, 0]
            out[label, seed][1, group, idx] = y[:, 1:].T
    assert all(np.isfinite(values).all() for values in out.values())
    return out


def verify_scales(nets):
    # Independently recover the frame statistics from per-clip means and variances.
    raw = np.load(frame_file("train", "mulaw"), mmap_mode="r")
    means, variances = [], []
    for i in range(0, len(raw), 32):
        x = raw[i : i + 32].astype(float)
        means.append(x.mean(1))
        variances.append(x.var(1))
    m = np.concatenate(means).reshape(360, 6, DIM)
    v = np.concatenate(variances).reshape(360, 6, DIM)
    for fold in range(4):
        ix = columns(fold)
        mean = m[:, ix].mean((0, 1))
        scale = np.sqrt((v[:, ix] + (m[:, ix] - mean) ** 2).mean((0, 1)))
        for params in nets.values():
            np.testing.assert_allclose(params["mean"][fold], mean, rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(
                params["scale"][fold], scale, rtol=1e-6, atol=1e-8
            )


def verify_brands(
    path,
    parts,
    cuts,
    *,
    source="temporal_brands",
    methods=(*BASELINES, *CANDIDATES),
    flip_pair=("temporal", "shuffled"),
):
    rows = [r for r in read(source) if r["channel"] == path]
    assert len(rows) == 19 * 2 * 3
    labels = np.array([r["label"] for split in parts for r in records(split)])
    for row in rows:
        profiles = np.array(
            [i for i, tv in enumerate(PROFILES) if tv["brand"] == row["brand"]]
        )
        ix = labels == row["event"]
        n = ix.sum()
        decisions = {}
        for name in methods:
            ref, tv = np.concatenate(
                [p[name, row["seed"]][:, profiles] for p in parts.values()], axis=2
            )[:, :, ix]
            cut = cuts[name, row["seed"], "preserve"][FOLDS[profiles], None]
            decisions[name] = np.stack((ref > cut, tv > cut))
            ranks = rankdata(np.c_[ref, tv], axis=1)[:, n:]
            auc = (ranks.sum(1) - n * (n + 1) / 2).mean() / n**2
            check(
                row,
                profiles=len(profiles),
                **{
                    name + "_fp": (ref > cut).mean(),
                    name + "_detection": (tv > cut).mean(),
                    name + "_auc": auc,
                },
            )
        flips = decisions[flip_pair[0]] != decisions[flip_pair[1]]
        check(row, reference_flip=flips[0].mean(), replay_flip=flips[1].mean())


def verify():
    nets, cnn = {}, {}
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("layer7", "", "standard"): old["limits"][:, 0, 2]}
    for name in (*BASELINES, *KERNELS):
        for seed, params in load_models(name).items():
            target = cnn if name in KERNELS else nets
            target[name, seed] = params
            for policy in POLICIES:
                cuts[name, seed, policy] = params[policy]
                if name == "temporal":
                    cuts["shuffled", seed, policy] = params[policy]
        print("Checked training", name, flush=True)
    verify_scales(cnn)
    totals = {key(r): r for r in read("temporal")}
    groups = {(key(r), int(r["fold"])): r for r in read("temporal_folds")}
    prior = {
        key(r): r for r in read("separate") if r["method"] in ("layer7", *BASELINES)
    }
    assert (len(totals), len(groups), len(prior)) == (744, 2976, 312)
    collected = defaultdict(dict)

    def add_cnn(split, path, data, labels, cuts):
        frames = load_frames(split, path)
        data.update(native_scores(frames, cnn, permutations(split, len(frames))))
        collected[path][split] = data

    verify_tables(nets, cuts, SETS, totals, groups, prior, [], extra=add_cnn)
    for path, parts in collected.items():
        verify_brands(path, parts, cuts)
        verify_pool(
            path,
            parts,
            cuts,
            prefix="temporal",
            networks=(*BASELINES, *CANDIDATES),
            methods=CANDIDATES,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

"""Rebuild the sound classifiers and check replay scores with PyTorch."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .contrastive_verify import key, verify_tables
from .fusion_eval import features, records, training_labels
from .fusion_train import combined_features
from .frequency_train import BANDS, frequency_weights
from .hybrid_eval import BASE, FREQUENCY, TRANSIENT
from .hybrid_train import STRENGTHS, fit_router
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_train import columns
from .nonlinear_verify import load_models
from .separate_eval import SETS
from .separate_verify import verify_pool
from .temporal_eval import load_frames
from .temporal_train import onset_weights, weighted_stats
from .temporal_verify import native_projections, verify_brands, verify_scales
from .verify import check


def verify_routers(nets):
    x = combined_features("mulaw").reshape(360, 6, -1)
    labels = training_labels() == "Gunshot"
    for fold in range(4):
        train = x[:, columns(fold)].astype(float).reshape(-1, x.shape[-1])
        w, b = fit_router(train, np.repeat(labels, 5))
        for (name, seed), p in nets.items():
            if "route_weight" in p:
                np.testing.assert_allclose(p["route_weight"][fold], w, atol=1e-10)
                np.testing.assert_allclose(p["route_bias"][fold], b, atol=1e-10)


def native_routes(x, p):
    gun = np.empty((2, len(FOLDS), x.shape[1]), dtype=bool)
    for fold in range(4):
        mask = FOLDS == fold
        w = torch.from_numpy(p["route_weight"][fold])

        def classify(j):
            data = np.hstack([x[k, :, j] for k in (1, 2, 5)])
            return (
                torch.from_numpy(data).double().mv(w) + p["route_bias"][fold] > 0
            ).numpy()

        gun[0, mask] = classify(0)
        for i in np.flatnonzero(mask):
            gun[1, i] = classify(i + 1)
    return gun


@torch.no_grad()
def score_native(x, nets, gunshot, known, *, study=TRANSIENT, bands=None):
    outputs = defaultdict(lambda: np.full((2, len(FOLDS), len(x)), np.nan))
    for ix, group, (name, seed), model, h in native_projections(x, nets):
        h = h.transpose(1, 2)
        z = torch.relu(h + model.second(torch.relu(model.first(h)))).transpose(1, 2)
        if model.attention is None:
            stats = torch.cat((z.mean(1), z.std(1, correction=0)), dim=1)
        else:
            stats = weighted_stats(z, model.attention(z).softmax(1))
        a = model.output(stats).view(-1, len(group) + 1)
        paths = {name: a}
        if name in STRENGTHS or name in BANDS:
            if name in BANDS:
                indices = [0] + (group + 1).tolist()
                amplitudes = (
                    torch.from_numpy(bands[ix][:, indices].copy())
                    .double()
                    .flatten(0, 1)
                )
                w = frequency_weights(amplitudes, name)
            else:
                w = onset_weights(z, STRENGTHS[name])
            g = model.output(weighted_stats(z, w)).reshape_as(a)
            mask = np.column_stack((gunshot[0, group[0], ix], gunshot[1, group, ix].T))
            paths[name] = torch.where(torch.from_numpy(mask), g, a)
            if known is not None and name in study.candidates:
                paths[name + "_known"] = torch.where(
                    torch.from_numpy(known[ix, None]), g, a
                )
        for label, values in paths.items():
            out = outputs[label, seed]
            out[0, group, ix] = values[:, 0].numpy()
            out[1, group, ix] = values[:, 1:].numpy().T
    assert all(np.isfinite(a).all() for a in outputs.values())
    return outputs


def check_routing(path, parts, routes, source):
    rows = [r for r in read(source) if r["channel"] == path]
    assert len(rows) == 4
    labels = np.array([r["label"] for split in parts for r in records(split)])
    predicted = np.concatenate([routes[split, path] for split in parts], axis=2)
    for row in rows:
        m = labels == row["event"]
        correct = predicted[int(row["kind"] == "replay")][:, m] == (
            row["event"] == "Gunshot"
        )
        check(
            row,
            sources=m.sum(),
            comparisons=correct.size,
            correct=correct.sum(),
            accuracy=correct.mean(),
        )


def check_sound_limits(parts, cuts, source, candidates):
    rows = read(source)
    assert len(rows) == len(candidates) * 6
    labels = np.array([r["label"] for split in parts for r in records(split)])
    for r in rows:
        event = labels == r["event"]

        def margins(name):
            model = (name, r["seed"])
            raw = np.concatenate([p[model] for p in parts.values()], axis=2)
            return raw[:, :, event] - cuts[*model, "preserve"][FOLDS, None]

        fp, tp = margins(BASE) > 0
        ref, tv = margins(r["method"])
        shift = np.sort(tv.ravel())[-tp.sum()]
        check(
            r,
            sound_label_shift=shift,
            before_fp=fp.mean(),
            after_fp=(ref >= shift).mean(),
            before_detection=tp.mean(),
            after_detection=(tv >= shift).mean(),
        )


def verify(scoring=None, *, study=TRANSIENT):
    prefix = study.name
    nets, cuts = {}, {}
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts["layer7", "", "standard"] = old["limits"][:, 0, 2]
        old_scores = old["validation"][:, 0]
    labels = training_labels()
    for name in study.fitted:
        for seed, p in load_models(name).items():
            nets[name, seed] = p
            for policy in POLICIES:
                cuts[name, seed, policy] = p[policy]
                if name in study.candidates:
                    cuts[name + "_known", seed, policy] = p[policy]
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
    verify_scales(nets)
    verify_routers(nets)
    predictions, routes = {}, {}
    for path in ("mulaw", "amr"):
        for split, paths in SETS.items():
            if path in paths:
                route = native_routes(features(split, path), nets[study.name, "347"])
                routes[split, path] = route
                known = np.array([r["label"] == "Gunshot" for r in records(split)])
                predictions[split, path] = score_native(
                    load_frames(split, path),
                    nets,
                    route,
                    known,
                    study=study,
                    bands=study.bands(split, path),
                )
                print("Recomputed", split, path, flush=True)
    if scoring is not None:
        scoring.result()
    totals = {key(r): r for r in read(prefix)}
    groups = {(key(r), int(r["fold"])): r for r in read(prefix + "_folds")}
    prior = {
        key(r): r
        for r in read(study.prior)
        if r["method"] in ("layer7", *study.controls)
    }
    assert (len(totals), len(groups), len(prior)) == (1320, 5280, 456)
    collected = defaultdict(dict)

    def add_frames(split, path, data, labels, cuts):
        data.update(predictions.pop((split, path)))
        collected[path][split] = data

    verify_tables({}, cuts, SETS, totals, groups, prior, [], extra=add_frames)
    check_sound_limits(
        collected["mulaw"], cuts, prefix + "_sound_limits", study.candidates
    )
    check_sound_limits(
        collected["amr"], cuts, prefix + "_amr_sound_limits", study.candidates
    )
    for path, parts in collected.items():
        check_routing(path, parts, routes, prefix + "_routing")
        verify_brands(
            path,
            parts,
            cuts,
            source=prefix + "_brands",
            methods=study.methods,
            flip_pair=study.flip,
        )
        comparisons = []
        if study == FREQUENCY:
            comparisons = [
                r for r in read("frequency_comparisons") if r["channel"] == path
            ]
            assert len(comparisons) == 3 * 2 * 3 * len(POLICIES) * 2
        verify_pool(
            path,
            parts,
            cuts,
            prefix=prefix,
            networks=study.methods,
            methods=study.candidates,
            baseline=BASE,
            comparisons=comparisons,
        )


def score(study):
    from .hybrid_eval import evaluate

    with threadpool_limits(limits=1):
        evaluate(study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score with NumPy in parallel with verification",
    )
    parser.add_argument(
        "--frequency",
        action="store_true",
        help="Use the audio frequency bands for gunshots",
    )
    args = parser.parse_args()
    study = FREQUENCY if args.frequency else TRANSIENT
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.score:
            with ProcessPoolExecutor(1) as pool:
                verify(pool.submit(score, study), study=study)
        else:
            verify(study=study)

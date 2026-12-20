"""Use the existing frozen replay models on external or physical recordings."""
import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .evaluate import save
from .external_audio import OUT, encoder, extract, mix, voices, window
from .fusion_eval import SOUNDS
from .hybrid_eval import band_weights, pool_scores
from .layer_eval import FOLDS
from .nonlinear_train import OUT as NETS, SEEDS
from .sound_thresholds import DIRECTORY
from .temporal_inputs import moments

RULES = ("shared", "separate")


def margins(frames, levels, model, cuts, fold):
    """One score margin per clip. The sound label is never passed in."""
    p = {
        k: v[fold].astype(float)
        for k, v in model.items()
        if k in ("mean", "scale") or "." in k
    }
    x = moments(frames).reshape(len(frames), -1)
    gun = x @ model["route_weight"][fold] + model["route_bias"][fold] > 0
    h = (frames.astype(float) - p["mean"]) / p["scale"]
    h = np.maximum(h @ p["project.weight"].T + p["project.bias"], 0)
    g, s = pool_scores(h, p, gun=band_weights(levels, "frequency"))
    score = np.where(gun, g, s)
    return score[None, :] - np.where(gun, cuts[:, 0, None], cuts[:, 1, None])


def score(x, levels, seed, folds=None):
    """For unknown devices, average four margins. Use one fit for a known brand."""
    n, count = x.shape[:2]
    if folds is not None and len(folds) != count:
        raise ValueError("Missing device assignments")
    with np.load(NETS / f"frequency-{seed}.npz") as f, np.load(
        DIRECTORY / "cutoffs.npz"
    ) as saved:
        model = dict(f)
        cuts = np.stack([saved[f"{rule}_{seed}"] for rule in RULES])
    result = np.full((len(RULES), 4, n, count), np.nan)
    for fold in range(4):
        cols = np.arange(count) if folds is None else np.flatnonzero(folds == fold)
        if not len(cols):
            continue
        for first in range(0, n, 8):
            block = slice(first, first + 8)
            frames = x[block][:, cols].reshape(-1, 26, 3072)
            amps = levels[block][:, cols].reshape(-1, 26, 4)
            out = margins(frames, amps, model, cuts[:, fold], fold)
            result[:, fold, block, :][:, :, cols] = out.reshape(
                len(RULES), -1, len(cols)
            )
    if np.isinf(result).any() or np.isnan(result).all(1).any():
        raise ValueError("Missing scores")
    return result


def aggregate(values, folds=None):
    if folds is None:
        assert np.isfinite(values).all()
        return values.mean(axis=1)
    return values.transpose(0, 2, 3, 1)[:, :, np.arange(len(folds)), folds]


def output(values, labels, codec, seed, kind, *, folds=None):
    scores = {"combined": aggregate(values, folds)}
    if folds is None:
        scores.update({str(f): values[:, f] for f in range(4)})
    for i, rule in enumerate(RULES):
        for name in SOUNDS:
            mask = labels == name
            if not mask.any():
                continue
            for fit, data in scores.items():
                positive = data[i, mask] > 0
                yield dict(
                    codec=codec,
                    event=name,
                    seed=seed,
                    rule=rule,
                    source=kind,
                    fit=fit,
                    recordings=mask.sum(),
                    comparisons=positive.size,
                    called_tv=positive.sum(),
                    rate=positive.mean(),
                )


def benchmark():
    labels = np.repeat(SOUNDS, [61, 51])
    rows = []
    for codec in ("mulaw", "amr"):
        x = np.load(OUT / f"external_{codec}.npy", mmap_mode="r")
        amp = np.load(OUT / f"bands_{codec}.npy")
        assert x.shape == (112, 34, 26, 3072) and amp.shape == (112, 34, 26, 4)
        for seed in SEEDS:
            direct = score(x[:, :1], amp[:, :1], seed)
            tv = score(x[:, 1:], amp[:, 1:], seed, FOLDS)
            rows.extend(output(direct, labels, codec, seed, "direct"))
            rows.extend(output(tv, labels, codec, seed, "simulation", folds=FOLDS))
            # Match the reference score to each profile's own held-out model.
            paired = direct[..., 0][:, FOLDS, :].transpose(0, 2, 1)
            paired_tv = aggregate(tv, FOLDS)
            for i, rule in enumerate(RULES):
                for event in SOUNDS:
                    a = paired[i, labels == event]
                    b = paired_tv[i, labels == event]
                    for name, flag in (
                        ("matched_reference", a > 0),
                        ("simulation_rank", b > a),
                    ):
                        rows.append(
                            dict(
                                codec=codec,
                                event=event,
                                seed=seed,
                                rule=rule,
                                source=name,
                                fit="matched",
                                recordings=len(a),
                                comparisons=a.size,
                                called_tv=flag.sum()
                                if name == "matched_reference"
                                else "",
                                rate=flag.mean(),
                            )
                        )
            print(codec, seed, flush=True)
    save("external", rows)


def read_manifest(path):
    """User-supplied, pre-aligned physical pairs. Never infer provenance from sound."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r.get("pair", "") for r in rows}) != len(rows):
        raise ValueError("Supply unique physical pair IDs")
    for r in rows:
        if (
            not all(
                (r.get(k) or "").strip()
                for k in ("pair", "brand", "model", "direct", "replay", "provenance")
            )
            or r.get("event") not in SOUNDS
        ):
            raise ValueError(
                "Missing event, recordings, TV model or source documentation"
            )
        if "avs325ks" in r["model"].lower().replace("-", "").replace(" ", ""):
            raise ValueError("The anchor device was used by every fit")
        if (path.parent / r["direct"]).resolve() == (
            path.parent / r["replay"]
        ).resolve():
            raise ValueError("Direct and replay paths must differ")
    return rows


def pairs(path):
    rows = read_manifest(path)
    folders = {r["brand"].lower(): int(r["fold"]) for r in table("profiles")}
    speech = voices("check")
    enc = encoder()
    results = []
    for codec in ("mulaw", "amr"):
        for i, r in enumerate(rows):
            brand = r["brand"].strip().lower()
            a, b = [window(path.parent / r[k]) for k in ("direct", "replay")]
            if np.allclose(a, b):
                raise ValueError("Identical audio cannot be a physical pair")
            frames, amp = extract(enc, mix(speech[i % len(speech)], [a, b]), codec)
            assignment = np.full(2, folders[brand]) if brand in folders else None
            for seed in SEEDS:
                values = score(frames[None], amp[None], seed, assignment)
                for rule, (d, t) in zip(
                    RULES, aggregate(values, assignment)[:, 0], strict=True
                ):
                    results.append(
                        dict(
                            pair=r["pair"],
                            event=r["event"],
                            codec=codec,
                            seed=seed,
                            rule=rule,
                            fit=folders.get(brand, "combined"),
                            direct_margin=d,
                            replay_margin=t,
                            false_alarm=int(d > 0),
                            detected=int(t > 0),
                            ranked=int(t > d),
                        )
                    )
    OUT.mkdir(exist_ok=True)
    dest = OUT / "physical_pairs.csv"
    with dest.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.pairs:
            pairs(args.pairs)
        else:
            benchmark()

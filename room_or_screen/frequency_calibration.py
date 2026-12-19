"""Exploratory check using the equal-weight model as the training target."""
import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import save
from .fusion_eval import SOUNDS, features, records, shared_cutoff, training_labels
from .hybrid_eval import BASE, FREQUENCY, route_clips, score_frames
from .layer_eval import FOLDS
from .layer_verify import read
from .nonlinear_train import OUT, SEEDS
from .separate_eval import SETS
from .temporal_eval import load_frames


def limits(reference, model, labels):
    """Use only out-of-fold predictions from each training subset."""
    values = []
    for fold, old in enumerate(reference["preserve"]):
        before = reference["validation"][fold]
        scores = model["validation"][fold]
        limit = shared_cutoff(before, scores, labels, old)
        for event in SOUNDS:
            mask = labels == event
            required = (before[mask, 1:] > old).sum()
            assert (scores[mask, 1:] > limit).sum() >= required
        values.append(limit)
    return np.array(values)


def evaluate():
    nets, cuts = {}, {}
    for seed in SEEDS:
        with np.load(OUT / f"{BASE}-{seed}.npz") as ref, np.load(
            OUT / f"frequency-{seed}.npz"
        ) as saved:
            nets["frequency", seed] = dict(saved)
            cuts[seed] = limits(ref, saved, training_labels())
    save(
        "frequency_cutoffs",
        [
            dict(
                seed=seed,
                fold=i,
                original=nets["frequency", seed]["preserve"][i],
                recalibrated=c,
            )
            for seed in SEEDS
            for i, c in enumerate(cuts[seed])
        ],
    )
    results = []
    for path in ("mulaw", "amr"):
        flags = {s: [] for s in SEEDS}
        labels = []
        for split, paths in SETS.items():
            if path not in paths:
                continue
            route = route_clips(features(split, path), nets["frequency", SEEDS[0]])
            scores, _ = score_frames(
                load_frames(split, path), nets, route, FREQUENCY.bands(split, path)
            )
            for (_, seed), values in scores.items():
                for_comparison = nets["frequency", seed]["preserve"]
                thresholds = np.stack((for_comparison, cuts[seed]))[:, FOLDS]
                flags[seed].append(values[None] > thresholds[:, None, :, None])
            labels.extend(r["label"] for r in records(split))
            print("Recalibrated", split, path, flush=True)
        # Verify the original counts only after fixing all new decisions.
        prior = {
            (r["event"], int(r["seed"]), r["method"]): r
            for r in read("frequency_pooled")
            if r["channel"] == path and r["policy"] == "preserve"
        }
        for seed in SEEDS:
            pooled = np.concatenate(flags[seed], axis=-1)
            for sound in SOUNDS:
                mask = np.array(labels) == sound
                old, new = pooled[..., mask]
                for i, key in enumerate(("false_alarms", "detections")):
                    assert old[i].sum() == int(prior[sound, seed, "frequency"][key])
                ref = prior[sound, seed, BASE]
                results.append(
                    dict(
                        channel=path,
                        seed=seed,
                        event=sound,
                        comparisons=new[0].size,
                        reference_fp=ref["false_alarm"],
                        reference_detection=ref["detection"],
                        false_alarms=new[0].sum(),
                        detections=new[1].sum(),
                        false_alarm=new[0].mean(),
                        detection=new[1].mean(),
                    )
                )
        save("frequency_calibration", results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()

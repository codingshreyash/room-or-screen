"""Set two replay cutoffs from out-of-fold predictions on training speakers."""
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .audio import CACHE, table
from .evaluate import save
from .fusion_eval import SOUNDS, shared_cutoff, training_labels
from .fusion_train import combined_features
from .hybrid_train import fit_router
from .nonlinear_train import OUT, SEEDS, columns

DIRECTORY = CACHE / "thresholds"
RULES = ("equal", "original", "shared", "separate", "joint")


def speaker_routes():
    """Repeat the training speaker splits and the held-out TV exclusions."""
    files = {r["source"]: r for r in table("sources")}
    speakers = np.array([files[r["source"]]["speaker"] for r in table("train")])
    labels = training_labels() == "Gunshot"
    x = combined_features("mulaw").reshape(len(labels), 6, -1).astype(float)
    routes = np.full((4, len(labels), 5), -1, dtype=np.int8)
    for a, b in GroupKFold(4).split(x, groups=speakers):
        assert set(speakers[a]).isdisjoint(speakers[b])
        for fold in range(4):
            keep = columns(fold)
            train = x[a][:, keep].reshape(-1, x.shape[-1])
            w, bias = fit_router(train, np.repeat(labels[a], len(keep)))
            routes[fold, b] = x[b][:, keep] @ w + bias > 0
    assert (routes >= 0).all()
    return routes.astype(bool)


def candidates(scores):
    """Ascending thresholds, one per attainable strict-greater replay count."""
    values = np.unique(np.asarray(scores, dtype=float))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite replay scores")
    mids = values[:-1] + np.diff(values) * 0.5
    mids = np.where(mids < values[1:], mids, values[:-1])
    return np.r_[np.nextafter(values[0], -np.inf), mids, values[-1]]


def counts(values, cuts):
    return values.size - np.searchsorted(np.sort(values), cuts, side="right")


def independently(scores, labels, needed):
    cuts = []
    for event, n in zip(SOUNDS, needed, strict=True):
        values = scores[labels == event, 1:].ravel()
        choices = candidates(values)
        cuts.append(choices[counts(values, choices) >= n][-1])
    return np.array(cuts)


def choose_together(scores, labels, predicted_gun, needed, old_fp, independent):
    """Check all threshold pairs, counting sound mistakes toward the true event."""
    n = len(labels)
    if (labels == SOUNDS[0]).sum() * 2 != n:
        raise ValueError("The count objective needs equally many clips of each sound")
    cuts, fps, tps = [], [], []
    for i, mask in enumerate((predicted_gun, ~predicted_gun)):
        values = scores[:, 1:][mask[:, 1:]]
        choices = candidates(values) if values.size else independent[i : i + 1]
        cuts.append(choices)
        fp, tp = [], []
        for sound in SOUNDS:
            rows = labels == sound
            fp.append(counts(scores[:, 0][rows & mask[:, 0]], choices))
            tp.append(counts(scores[:, 1:][rows[:, None] & mask[:, 1:]], choices))
        fps.append(np.array(fp))
        tps.append(np.array(tp))
    feasible = (tps[0][:, :, None] + tps[1][:, None, :] >= needed[:, None, None]).all(
        axis=0
    )
    i, j = np.nonzero(feasible)
    if not len(i):
        raise ValueError("No threshold pair meets both training targets")
    fp = fps[0][:, i] + fps[1][:, j]
    worst = (fp - old_fp[:, None]).max(0)
    distance = (cuts[0][i] - independent[0]) ** 2 + (cuts[1][j] - independent[1]) ** 2
    winner = np.lexsort((distance, fp.sum(0), worst))[0]
    return np.array([cuts[0][i[winner]], cuts[1][j[winner]]])


def decisions(scores, predicted_gun, cuts):
    """Select the threshold for each clip using its own sound prediction."""
    return scores > np.where(predicted_gun, cuts[0], cuts[1])


def fit_rules(reference, scores, labels, predicted_gun, old_cut, original):
    before = reference > old_cut
    masks = [labels == event for event in SOUNDS]
    needed = np.array([before[m, 1:].sum() for m in masks])
    old_fp = np.array([before[m, 0].sum() for m in masks])
    separate = independently(scores, labels, needed)
    common = shared_cutoff(reference, scores, labels, old_cut)
    joint = choose_together(scores, labels, predicted_gun, needed, old_fp, separate)
    return dict(
        equal=np.repeat(old_cut, 2),
        original=np.repeat(original, 2),
        shared=np.repeat(common, 2),
        separate=separate,
        joint=joint,
    )


def fit():
    labels = training_labels()
    routes = speaker_routes()
    rows, cutoffs = [], {}
    for seed in SEEDS:
        with np.load(OUT / f"pointwise-{seed}.npz") as baseline, np.load(
            OUT / f"frequency-{seed}.npz"
        ) as model:
            ref = baseline["validation"]
            scores = model["validation"]
            assert scores.shape == ref.shape == routes.shape
            for f, gun in enumerate(routes):
                rules = fit_rules(
                    ref[f],
                    scores[f],
                    labels,
                    gun,
                    baseline["preserve"][f],
                    model["preserve"][f],
                )
                assert tuple(rules) == RULES
                for rule, cuts in rules.items():
                    cutoffs.setdefault(f"{rule}_{seed}", []).append(cuts)
                    picked = decisions(
                        ref[f] if rule == "equal" else scores[f], gun, cuts
                    )
                    for k, event in enumerate(SOUNDS):
                        mask = labels == event
                        target = int((ref[f, mask, 1:] > baseline["preserve"][f]).sum())
                        n = int(picked[mask, 1:].sum())
                        if rule in ("shared", "joint"):
                            assert n >= target
                        rows.append(
                            dict(
                                seed=seed,
                                fold=f,
                                rule=rule,
                                event=event,
                                cutoff=cuts[k],
                                references=mask.sum(),
                                replays=picked[mask, 1:].size,
                                wrong_sound=(gun[mask] != (k == 0)).sum(),
                                target=target,
                                false_alarms=picked[mask, 0].sum(),
                                detections=n,
                            )
                        )
        print("Calibrated", seed, "on training speakers", flush=True)
    DIRECTORY.mkdir(exist_ok=True)
    np.savez(DIRECTORY / "cutoffs.npz", **cutoffs)
    save("thresholds_training", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        fit()

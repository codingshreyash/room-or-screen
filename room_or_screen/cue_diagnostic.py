"""Change one input at a time on clips with no added TV filter."""
import numpy as np

from .cue_inputs import CONTROLS, OUT, comparison_pairs
from .fusion_eval import SOUNDS, records
from .fusion_train import LAYERS
from .layer_eval import FOLDS
from .nonlinear_eval import POLICIES
from .nonlinear_train import OUT as FITS

# The columns in each block encode event, speech, room as three bits.
# The first four are the original and three swaps. The last four invert all bits.
BITS = np.array([0, 4, 2, 1, 7, 3, 5, 6])


def edges(change):
    return [
        (i, int(np.flatnonzero(BITS == (bits ^ change))[0]))
        for i, bits in enumerate(BITS)
        if bits < (bits ^ change)
    ]


def retrieval(h):
    # One candidate per block, always the same sound type. Change voice AND room.
    unit = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
    hits = []
    for a, b in edges(3):
        similarity = unit[:, a] @ unit[:, b].T
        for scores in (similarity, similarity.T):
            winners = scores == scores.max(1, keepdims=True)
            hits.extend(winners.diagonal() / winners.sum(1))
    return np.mean(hits)


def measures(h, y, cut):
    other = [
        j for i in range(8) for pair in edges(3) if i in pair for j in pair if i != j
    ]
    result = dict(
        same_event_r=np.corrcoef(y.ravel(), y[:, other].ravel())[0, 1],
        retrieval=retrieval(h),
    )
    decision = y > cut
    for name, change in (("event", 4), ("speech", 2), ("room", 1)):
        a, b = zip(*edges(change))
        result[name + "_flip"] = (decision[:, a] != decision[:, b]).mean()
        result[name + "_shift"] = np.abs(y[:, a] - y[:, b]).mean() / y.std()
    return result


def diagnose(method, seed, controls=CONTROLS):
    with np.load(FITS / f"{method}-{seed}.npz") as saved:
        p = dict(saved)
    for split in controls:
        raw = np.load(OUT / f"{split}.npy")
        x = np.concatenate([raw[k - 1] for k in LAYERS], axis=-1).astype(float)
        rows = records(split)
        labels = np.array([rows[a]["label"] for a, b in comparison_pairs(split)])
        for sound in SOUNDS:
            block = x.reshape(-1, 8, x.shape[1])[labels == sound]
            per_fold = []
            for f in range(4):
                z = (block - p["mean"][f]) / p["scale"][f]
                h = np.maximum(z @ p["weight"][f].T + p["bias"][f], 0)
                y = h @ p["output"][f, 0] + p["intercept"][f, 0]
                per_fold.append((h, y))
            for policy in POLICIES:
                stats = [
                    measures(h, y, p[policy][f]) for f, (h, y) in enumerate(per_fold)
                ]
                averages = {
                    k: np.average([r[k] for r in stats], weights=np.bincount(FOLDS))
                    for k in stats[0]
                }
                yield dict(
                    split=split,
                    event=sound,
                    method=method,
                    seed=seed,
                    policy=policy,
                    candidates=len(block),
                    chance=1 / len(block),
                    **averages,
                )

"""Score both checkpoints on the same clips. Keep earlier and fresh tests separate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .audio_decision import CLASSES, assets, load
from .audio_projection import QUESTION
from .diverse_connector import PATH, WORDS, coordinates
from .diverse_eval import SETS, demo, infer, paired, test_data, test_labels
from .diverse_inputs import LABELS, OUT
from .evaluate import save
from .pair_inputs import FRESH, fingerprint
from .pair_train import FINAL, RUN, schedule, signature, write

SPLITS = {**SETS, "matched": slice(343, 451)}
BINARY = ("external", "matched")
METHODS = ("linear", "start", "trained")


def inputs():
    with np.load(FRESH) as z:
        assert str(z["digest"]) == fingerprint(table("pairs"))
        new = z["x"]
    x = np.vstack((test_data(), new))
    assert x.shape == (451, 12288)
    with np.load(OUT / "linear.npz") as clf:
        linear = (x[:, :6144] @ clf["w"] + clf["bias"]).argmax(1)
    with np.load(OUT / "controls.npz") as c:
        np.testing.assert_array_equal(linear[:343], c["expanded"].argmax(1))
        coords = np.vstack((c["coords"], coordinates(new)[0]))
    return coords, linear


def checkpoints():
    with np.load(PATH) as start, np.load(FINAL) as final:
        p, q = start["weights"], final["weights"]
        assert len(json.loads(str(final["trace"]))) == 634
    np.testing.assert_array_equal(p[: len(WORDS)], q[: len(WORDS)])
    assert not np.array_equal(p, q) and np.isfinite(q).all()
    return p, q


def key(tokens, question):
    h = hashlib.sha256(tokens.tobytes())
    h.update(str(question).encode())
    return h.hexdigest()


def score():
    import mlx.core as mx

    assets()
    mx.set_cache_limit(256 * 1024**2)
    coords, _ = inputs()
    initial, final = checkpoints()
    model = load()
    for name, weights in (("trained", final), ("start", initial)):
        tokens = coords @ weights
        for split, ix in SPLITS.items():
            if name == "start" and split != "matched":
                continue  # The published baseline already contains these scores.
            for task, question in (("choice", None), ("scream", QUESTION)):
                if task == "scream" and split not in BINARY:
                    continue
                path = RUN / f"{name}_{split}_{task}.npz"
                digest = key(tokens[ix], question)
                if path.exists():
                    with np.load(path) as previous:
                        if digest == str(previous["digest"]):
                            continue
                print("Scoring", name, split, task, flush=True)
                probs = infer(model, tokens[ix], question)
                write(path, scores=probs, digest=digest)
                print(
                    "Saved",
                    path.name,
                    "peak GB",
                    round(mx.get_peak_memory() / 1e9, 2),
                    flush=True,
                )


def predictions():
    coords, linear = inputs()
    methods = dict(zip(("start", "trained"), checkpoints(), strict=True))
    answers = {"linear": linear}
    for name, w in methods.items():
        tokens = coords @ w
        answers[name] = np.full(len(linear), -1)
        answers[name + "_yes"] = np.full(len(linear), -1)
        for split, ix in SPLITS.items():
            for task, question in (("choice", None), ("scream", QUESTION)):
                if task == "scream" and split not in BINARY:
                    continue
                if name == "start" and split != "matched":
                    f = "connector" if task == "choice" else "scream"
                    p = np.load(OUT / f"{f}_scores.npy")[ix]
                else:
                    with np.load(RUN / f"{name}_{split}_{task}.npz") as z:
                        assert str(z["digest"]) == key(tokens[ix], question)
                        p = z["scores"]
                assert p.shape == (ix.stop - ix.start, 3 if question is None else 2)
                assert np.isfinite(p).all() and p.min() >= 0
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
                answers[name if question is None else name + "_yes"][ix] = p.argmax(1)
    return answers


def evidence(split, coords, labels):
    """Inspect the sound weights that enter the connector before the correction."""
    probs = coords[:, : len(WORDS)]
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
    return dict(
        split=split,
        n=len(labels),
        top_match=int((probs.argmax(1) == labels).sum()),
        target_above_95=int((probs[np.arange(len(labels)), labels] > 0.95).sum()),
    )


def training():
    with np.load(OUT / "train.npz") as z, np.load(PATH) as p, np.load(FINAL) as q:
        y = z["y"]
        batches = schedule(y, z["source"])
        a, _ = coordinates(z["x"])
        assert signature(a, p["weights"], batches) == str(q["run_id"])
        trace = json.loads(str(q["trace"]))
    history = []
    for n, ((task, rows, targets), entry) in enumerate(
        zip(batches, trace, strict=True), 1
    ):
        order = ("No", "Yes") if task.binary else tuple(LABELS[k] for k in task.classes)
        assert entry["step"] == n and np.isfinite([entry["loss"], entry["grad"]]).all()
        history.append(
            dict(
                step=n,
                question=task.text,
                options="|".join(order),
                train_rows="|".join(map(str, rows)),
                targets="|".join(order[t] for t in targets),
                loss=entry["loss"],
                gradient_norm=entry["grad"],
            )
        )
    used = [i for _, batch, _ in batches for i in batch]
    return history, evidence("training", a[used], y[used])


def summarize(truth, pred, rows):
    clips, rates, changes, binary = [], [], [], []
    for split, ix in SPLITS.items():
        y = truth[ix]
        for i, k in enumerate(y):
            j = i + ix.start
            overlap = rows[i]["overlap"] if split == "matched" else ""
            clips.append(
                dict(
                    split=split,
                    clip=i,
                    truth=CLASSES[k],
                    overlap=overlap,
                    **{method: CLASSES[pred[method][j]] for method in METHODS},
                    **{
                        name: pred[name][j] if split in BINARY else ""
                        for name in ("start_yes", "trained_yes")
                    },
                )
            )
        groups = {"all": np.ones(len(y), dtype=bool)}
        if split == "matched":
            also = np.array([bool(r["overlap"]) for r in rows])
            groups.update(single=(y != 2) & ~also, multiple=also)
        for method in METHODS:
            guessed = pred[method][ix]
            for group, mask in groups.items():
                hit = (guessed == y) & mask
                rates.append(
                    dict(
                        split=split,
                        group=group,
                        method=method,
                        n=mask.sum(),
                        correct=hit.sum(),
                        accuracy=hit.sum() / mask.sum(),
                        **{
                            label.lower(): ((y == k) & hit).sum()
                            for k, label in enumerate(CLASSES)
                        },
                    )
                )
            if method != "trained":
                changes.append(
                    dict(
                        split=split,
                        baseline=method,
                        n=len(y),
                        **paired(pred["trained"][ix], guessed, y),
                    )
                )
            if split in BINARY and method != "linear":
                yes = pred[method + "_yes"][ix] == 1
                pos = y == 1
                binary.append(
                    dict(
                        split=split,
                        method=method,
                        hits=(yes & pos).sum(),
                        misses=(~yes & pos).sum(),
                        false_alarms=(yes & ~pos).sum(),
                        correct_no=(~yes & ~pos).sum(),
                    )
                )
    return clips, rates, changes, binary


def report():
    rows = table("pairs")
    truth = np.r_[test_labels(), [CLASSES.index(r["label"]) for r in rows]]
    clips, rates, changes, binary = summarize(truth, predictions(), rows)
    history, train_weights = training()
    coords, _ = inputs()
    weights = [train_weights] + [
        evidence(split, coords[ix], truth[ix]) for split, ix in SPLITS.items()
    ]
    for name, out in (
        ("pairs_acoustic", weights),
        ("pairs_clips", clips),
        ("pairs", rates),
        ("pairs_changes", changes),
        ("pairs_scream", binary),
        ("pairs_training", history),
    ):
        save(name, out)
    for r in rates:
        print(r["split"], r["group"], r["method"], int(r["correct"]), int(r["n"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["score", "report", "clip"])
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--question", default="choice")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.mode == "clip":
            if not args.clip:
                parser.error("Provide --clip")
            demo(args.clip, args.question, checkpoint=FINAL)
        else:
            {"score": score, "report": report}[args.mode]()

"""Compare the same recordings with the same options across the frozen systems."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .audio_decision import (
    CLASSES,
    assets,
    coefficients,
    external_set,
    fit,
    load,
    reader,
)
from .audio_projection import QUESTION
from .diverse_connector import PATH, WORDS, coordinates
from .diverse_inputs import OUT, EXTERNAL, summaries
from .evaluate import save
from .external_audio import encoder, extract, window
from .layer_verify import read

SETS = {"external": slice(0, 163), "audioset": slice(163, 343)}
CONTROLS = ("original", "expanded", "expanded_rich", "acoustic")


def test_data():
    frames = np.load(EXTERNAL / "external_mulaw.npy", mmap_mode="r")[:, 0]
    external = np.vstack([summaries(frames), np.load(OUT / "speech_features.npy")])
    np.testing.assert_allclose(external[:, :6144], external_set(), rtol=1e-5, atol=1e-5)
    with np.load(OUT / "eval.npz") as other:
        return np.vstack([external, other["x"]])


def test_labels():
    with np.load(OUT / "eval.npz") as other:
        labels = other["y"]
    assert np.bincount(labels).tolist() == [60, 60, 60]
    return np.r_[np.repeat(np.arange(3), [61, 51, 51]), labels]


def prepare():
    """Fit all linear controls on the training set. Cache no test labels here."""
    test = test_data()
    scores = {"original": coefficients(test[:, :6144], fit())}
    with np.load(OUT / "train.npz") as data:
        y = data["y"]
        keep = y < 3
        x = data["x"][keep]
        assert np.bincount(y[keep]).tolist() == [1080] * 3
        for name, width in (("expanded", 6144), ("expanded_rich", 12288)):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=100, class_weight="balanced", max_iter=500),
            )
            clf.fit(x[:, :width], y[keep])
            assert clf[-1].n_iter_[0] < 500
            scores[name] = clf.predict_proba(test[:, :width])
    coords, logits = coordinates(test)
    scores["acoustic"] = logits[:, :3]
    np.savez(OUT / "controls.npz", coords=coords, **scores)


def infer(model, tokens, question=None, *, batch_size=6):
    import mlx.core as mx

    forward, _ = reader(model, question=question)
    results = []
    for i in range(0, len(tokens), batch_size):
        logits = forward(mx.array(tokens[i : i + batch_size]))
        p = np.array(mx.softmax(logits, axis=1))
        results.append(p)
        if i % 60 == 0 and len(tokens) > 1:
            print(i, len(tokens), flush=True)
    probs = np.concatenate(results)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    return probs


def run():
    import mlx.core as mx

    assets()
    mx.set_cache_limit(256 * 1024 * 1024)
    with np.load(PATH) as saved, np.load(OUT / "controls.npz") as prepared:
        p = saved["weights"]
        coords = prepared["coords"]
    tokens = coords @ p
    control = coords[:163, : len(WORDS)] @ p[: len(WORDS)]
    assert np.isfinite(tokens).all() and tokens.shape == (343, 8192)
    model = load()
    for name, x, question in [
        ("connector", tokens, None),
        ("scream", tokens[:163], QUESTION),
        ("before", control, None),
    ]:
        print("Scoring", name, flush=True)
        if name == "connector":
            main = infer(model, x[:163], question)
            np.save(OUT / "external_scores.npy", main)
            values = np.vstack([main, infer(model, x[163:], question)])
        else:
            values = infer(model, x, question)
        np.save(OUT / f"{name}_scores.npy", values)
        print(
            "Completed",
            name,
            len(values),
            "peak GB",
            round(mx.get_peak_memory() / 1e9, 2),
            flush=True,
        )


def paired(after, before, truth):
    hit = after == truth
    old = before == truth
    won = int((hit & ~old).sum())
    lost = int((old & ~hit).sum())
    return dict(
        gains=won,
        losses=lost,
        delta=(won - lost) / len(hit),
        sign_p=binomtest(won, won + lost).pvalue if won + lost else 1.0,
    )


def report():
    truth = test_labels()
    with np.load(OUT / "controls.npz") as saved:
        pred = {k: saved[k].argmax(1) for k in CONTROLS}
    for name in ["connector", "before", "scream"]:
        pred[name] = np.load(OUT / f"{name}_scores.npy").argmax(1)
    old = [r for r in read("audio_decision") if r["method"] == "classifier"]
    for i, row in enumerate(old):
        assert row["event"] == CLASSES[i]
        count = np.bincount(pred["original"][:163][truth[:163] == i], minlength=3)
        np.testing.assert_array_equal(count, [int(row[c.lower()]) for c in CLASSES])
    history = json.loads((OUT / "history.json").read_text())
    training = [
        dict(
            step=row["step"],
            stage=row["kind"],
            question=row["question"],
            answer_order="|".join(row["classes"]),
            examples_per_answer="|".join(map(str, row["sizes"])),
            loss=row["loss"],
        )
        for row in history
    ]
    rates, comparisons, decisions = [], [], []
    for split, ix in SETS.items():
        y = truth[ix]
        methods = (*CONTROLS, "connector") + (
            ("before",) if split == "external" else ()
        )
        for method in methods:
            guessed = pred[method][ix]
            print(split, method, int((guessed == y).sum()), len(y), flush=True)
            for k, event in enumerate(CLASSES):
                counts = np.bincount(guessed[y == k], minlength=3)
                rates.append(
                    dict(
                        split=split,
                        method=method,
                        event=event,
                        n=counts.sum(),
                        gunshot=counts[0],
                        screaming=counts[1],
                        speech=counts[2],
                        correct=counts[k],
                        accuracy=counts[k] / counts.sum(),
                    )
                )
            if method != "connector":
                comparisons.append(
                    dict(
                        split=split,
                        baseline=method,
                        n=len(y),
                        **paired(pred["connector"][ix], guessed, y),
                    )
                )
        for i, label in enumerate(y):
            decisions.append(
                dict(
                    split=split,
                    clip=i,
                    truth=CLASSES[label],
                    **{
                        name: CLASSES[pred[name][ix][i]] if name in methods else ""
                        for name in (*CONTROLS, "connector", "before")
                    },
                    scream_yes=pred["scream"][i] if split == "external" else "",
                )
            )
    binary = []
    for k, event in enumerate(CLASSES):
        a = pred["scream"][truth[:163] == k]
        binary.append(
            dict(
                event=event,
                n=len(a),
                yes=a.sum(),
                no=len(a) - a.sum(),
                correct=(a == (k == 1)).sum(),
            )
        )
    print(binary, flush=True)
    for name, rows in [
        ("diverse", rates),
        ("diverse_training", training),
        ("diverse_paired", comparisons),
        ("diverse_clips", decisions),
        ("diverse_scream", binary),
    ]:
        save(name, rows)


def demo(path, question, *, linear=False, checkpoint=PATH):
    if not linear:
        assets()
    sound = window(path)
    frames, _ = extract(
        encoder(), [sound * min(0.05, 0.99 / abs(sound).max())], "mulaw"
    )
    x = summaries(frames)
    if linear:
        from scipy.special import softmax

        with np.load(OUT / "linear.npz") as saved:
            p = softmax(x[0, :6144] @ saved["w"] + saved["bias"])
        labels = CLASSES
    else:
        coords, _ = coordinates(x)
        with np.load(checkpoint) as saved:
            tokens = coords @ saved["weights"]
        q = {"choice": None, "scream": QUESTION}.get(question, question)
        labels = CLASSES if q is None else ("no", "yes")
        p = infer(load(), tokens, q)[0]
    print(
        json.dumps(
            dict(
                choice=labels[p.argmax()],
                scores=dict(zip(labels, p.tolist(), strict=True)),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "score", "report", "clip"])
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--question", default="choice")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.mode == "clip":
            if not args.clip:
                parser.error("Provide --clip")
            if args.linear and args.question != "choice":
                parser.error("The linear control only supports the three-way choice")
            demo(args.clip, args.question, linear=args.linear)
        else:
            {"prepare": prepare, "score": run, "report": report}[args.mode]()

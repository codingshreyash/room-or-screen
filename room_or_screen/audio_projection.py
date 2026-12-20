"""Train two continuous audio tokens through a frozen, bidirectional Decision model."""
import argparse
from pathlib import Path
import json

import numpy as np
from threadpoolctl import threadpool_limits

from .audio_decision import (
    CLASSES,
    MODEL,
    assets,
    external_set,
    load,
    reader,
    training_set,
)
from .evaluate import save
from .external_audio import encoder, extract, window
from .temporal_inputs import moments

QUESTION = "Is a person screaming in the audio?"
CHECKPOINT = MODEL / "audio.npz"


def features(x, mean, components):
    return np.column_stack(((x - mean) @ components, np.ones(len(x)))).astype("f4")


def initialize(x, y, basis, dim=128):
    x = x.astype(float)
    mean = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - mean) / scale
    # Keep the leading training directions. Do not use test clips for PCA.
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    largest = vt[:dim].T
    scale_pc = np.sqrt(np.mean(np.sum((z @ largest) ** 2, axis=1)))
    components = largest / scale[:, None] / scale_pc
    h = features(x, mean, components)
    weights = 1 / np.bincount(y)[y]
    weights *= len(y) / weights.sum()
    lhs = (h.T * weights) @ h + np.eye(h.shape[1]) * 0.2
    rhs = (h.T * weights) @ np.eye(3)[y]
    proj = (np.linalg.solve(lhs, rhs) @ basis).astype("f4")
    return h, mean, components, proj


def train(model):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    x, y = training_set()
    forward, basis = reader(model)
    h, mean, components, init = initialize(x, y, np.array(basis))
    params = {"p": mx.array(init)}
    optimizer = optim.Adam(learning_rate=float(mx.std(basis).item()) * 0.025)

    def loss(params, batch, labels):
        logits = forward(batch @ params["p"])
        return nn.losses.cross_entropy(logits, labels).mean()

    step = mx.value_and_grad(loss)
    rng = np.random.default_rng(612)
    batches = np.stack(
        [rng.permutation(np.flatnonzero(y == c))[:32] for c in range(3)], axis=1
    )
    for i, idx in enumerate(batches, 1):
        value, grads = step(params, mx.array(h[idx]), mx.array(y[idx], dtype=mx.int32))
        params = optimizer.apply_gradients(grads, params)
        mx.eval(value, params, optimizer.state)
        print(
            "Batch",
            i,
            "loss",
            round(value.item(), 4),
            "peak GB",
            round(mx.get_peak_memory() / 1e9, 2),
            flush=True,
        )
    final = np.array(params["p"])
    if not np.isfinite(final).all() or np.array_equal(init, final):
        raise ValueError("Invalid projection update")
    np.savez(CHECKPOINT, mean=mean, components=components, initial=init, trained=final)


def predict(model, tokens, question=None):
    import mlx.core as mx

    forward, _ = reader(model, question=question)
    values = []
    for i in range(0, len(tokens), 4):
        logits = forward(mx.array(tokens[i : i + 4]))
        values.append(np.array(mx.softmax(logits, axis=-1)))
    p = np.concatenate(values)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    return p


def run(model):
    with np.load(CHECKPOINT) as saved:
        h = features(external_set(), saved["mean"], saved["components"])
        rows = []
        for name, q in [("initial", None), ("trained", None), ("trained", QUESTION)]:
            probs = predict(model, h @ saved[name], q)
            labels = np.repeat(np.arange(3), [61, 51, 51])
            pred = probs.argmax(1)
            for k, event in enumerate(CLASSES):
                chosen = pred[labels == k]
                counts = np.bincount(chosen, minlength=probs.shape[1])
                correct = counts[int(k == 1) if q else k]
                rows.append(
                    dict(
                        projection=name,
                        question="scream" if q else "choice",
                        event=event,
                        n=len(chosen),
                        gunshot="" if q else counts[0],
                        screaming=counts[1],
                        speech="" if q else counts[2],
                        no=counts[0] if q else "",
                        correct=correct,
                        accuracy=correct / len(chosen),
                    )
                )
            print(
                name, q, sum(r["correct"] for r in rows[-3:]), len(labels), flush=True
            )
    save("audio_projection", rows)


def demo(path, question):
    clip = window(path)
    frames, _ = extract(encoder(), [clip * min(0.05, 0.99 / abs(clip).max())], "mulaw")
    with np.load(CHECKPOINT) as saved:
        h = features(moments(frames).reshape(1, -1), saved["mean"], saved["components"])
        tokens = h @ saved["trained"]
    scores = predict(load(), tokens, question)[0]
    labels = ("no", "yes") if question else CLASSES
    print(
        json.dumps(
            dict(
                choice=labels[scores.argmax()],
                scores=dict(zip(labels, scores.tolist(), strict=True)),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path)
    parser.add_argument(
        "--question",
        default="choice",
        help="choice, scream or a short yes/no question about these sounds",
    )
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    assets()
    with threadpool_limits(limits=1):
        if args.clip:
            question = {"choice": None, "scream": QUESTION}.get(
                args.question, args.question
            )
            if not CHECKPOINT.exists():
                parser.error(
                    "Run make audio-decision first to fit the local audio projection"
                )
            demo(args.clip, question)
        else:
            model = load()
            if not args.eval_only:
                train(model)
            run(model)

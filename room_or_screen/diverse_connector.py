"""Train the audio projection through the frozen 8B reader on multiple prompts."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .audio_decision import ANCHORS, MODEL, assets, load, reader
from .diverse_acoustic import embeddings
from .diverse_inputs import LABELS, OUT, SEED

WORDS = (
    *ANCHORS,
    "alarm",
    "dog bark",
    "cough",
    "explosion",
    "laughter",
    "car horn",
    "whistle",
    "whisper",
)
DESCRIPTIONS = (
    "a gunshot",
    "someone screaming",
    "only ordinary speech",
    "an alarm",
    "a dog barking",
    "a cough",
    "an explosion",
    "someone laughing",
    "a vehicle horn",
    "whistling",
    "someone whispering",
)
CHOICES = (
    "Which option best describes the recording?",
    "What do you hear along with the voice, if anything?",
    "Pick the closest description of the sounds on the line.",
    "Is the speaker accompanied by a gunshot, a scream or neither?",
    "Which label matches this audio?",
    "Identify the acoustic event, or select speech alone if there is none.",
)
YES_NO = ("Can you hear {} in the clip?", "Does this recording contain {}?")
PATH = OUT / "connector.npz"


@dataclass(frozen=True)
class Task:
    text: str
    classes: tuple
    binary: bool
    individual: bool = False

    def batches(self, y, rng):
        # Each group contains one sound. The supervision is used only for training.
        for k in self.classes:
            ix = np.flatnonzero(y == k)
            yield rng.choice(ix, 1) if self.individual else ix

    def reader(self, model):
        if self.binary:
            return reader(model, question=self.text)[0]
        return reader(model, self.classes, choice_question=self.text)[0]


def tasks():
    choices = [
        Task(q, p, False) for q, p in zip(CHOICES, permutations(range(3)), strict=True)
    ]
    binary = []
    for j, question in enumerate(YES_NO):
        for k, description in enumerate(DESCRIPTIONS):
            # The other class supplies the "no" examples.
            other = (k + 1 + j) % len(LABELS)
            binary.append(Task(question.format(description), (other, k), True))
    first = choices + binary
    order = np.random.default_rng(SEED).permutation(len(first))
    individual = choices + [t for t in binary if t.classes[1] < 3]
    return [first[i] for i in order] + [
        Task(t.text, t.classes, t.binary, True) for t in individual
    ]


def prototypes(model):
    import mlx.core as mx
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = [tok.encode(word, add_special_tokens=False).ids for word in WORDS]
    assert len(ids) == len(LABELS) and all(len(a) == 2 for a in ids)
    return (
        model.model.embed_tokens(mx.array(ids)).astype(mx.float32).reshape(len(ids), -1)
    )


def coordinates(x):
    h, logits = embeddings(x)
    return np.column_stack([softmax(logits / 0.75, axis=1), h]), logits


def train():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    with np.load(OUT / "train.npz") as data:
        a, _ = coordinates(data["x"])
        y = data["y"]
    rng = np.random.default_rng(SEED + 1)
    model = load()
    anchors = prototypes(model)
    n = len(WORDS)
    sigma = float(mx.std(anchors).item())
    params = {"residual": mx.zeros((a.shape[1] - n, anchors.shape[1]))}
    optimizer = optim.Adam(learning_rate=0.0015 * sigma)
    trace = []
    for i, task in enumerate(tasks(), 1):
        indices = list(task.batches(y, rng))
        batch = mx.array(np.stack([a[ix].mean(0) for ix in indices]))
        # The map is linear after the individual acoustic outputs. Averaging
        # before projecting is equivalent to averaging the two audio tokens.
        target = mx.arange(len(indices), dtype=mx.int32)
        forward = task.reader(model)

        def loss(p):
            tokens = batch[:, :n] @ anchors + batch[:, n:] @ p["residual"]
            return nn.losses.cross_entropy(forward(tokens), target).mean()

        value, grad = mx.value_and_grad(loss)(params)
        params = optimizer.apply_gradients(grad, params)
        mx.eval(value, params, optimizer.state)
        if not np.isfinite(value.item()):
            raise ValueError("Nonfinite decision loss")
        trace.append(
            dict(
                step=i,
                kind="individual" if task.individual else "class_mean",
                question=task.text,
                classes=[LABELS[k] for k in task.classes],
                sizes=list(map(len, indices)),
                loss=round(value.item(), 7),
            )
        )
        print(
            i,
            task.text,
            trace[-1]["sizes"],
            trace[-1]["loss"],
            "peak GB",
            round(mx.get_peak_memory() / 1e9, 2),
            flush=True,
        )
    residual = np.array(params["residual"])
    assert np.isfinite(residual).all() and np.any(residual)
    projection = np.vstack((np.array(anchors), residual))
    np.savez(PATH, weights=projection)
    return trace


if __name__ == "__main__":
    import json

    assets()
    with threadpool_limits(limits=2):
        history = train()
    (OUT / "history.json").write_text(json.dumps(history, indent=2) + "\n")

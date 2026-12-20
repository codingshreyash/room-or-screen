"""Small supervised audio adapter for one three-way Nemotron Decision question."""
import hashlib
import json
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE
from .evaluate import save
from .external_audio import OUT
from .fusion_eval import SOUNDS, training_labels
from .temporal_inputs import frame_file, moments

MODEL = CACHE / "decision"
MLX = "pratikgx/NVIDIA-Nemotron-3.5-Decision-8B-mlx-4bit/resolve/3aee4c192048f2037b9acad984ced5619d25fbd2"
NV = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/resolve/cb83b363e8cbef0b2345a5f656eee0c5fc820146"
FILES = {
    "model.safetensors": (
        MLX,
        "c4fd8f117dc3f9f2781c39126cea419f4366dae946916962a6847384c801f382",
    ),
    "config.json": (
        MLX,
        "9e1c26099d99b1ef5ed4cbaa4fa7089e08ba698c5b198f89e964dda50633346f",
    ),
    "tokenizer.json": (
        NV,
        "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    ),
    "decision_template.jinja": (
        NV,
        "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8",
    ),
    "decision.json": (
        NV,
        "8d28caeb579e0f123a3ee482ed15ef0988d78de777a3c285e4cbdaf5166c7f2b",
    ),
}
CLASSES = (*SOUNDS, "Speech")
ANCHORS = ("gunshot", "scream", "voice only")
OPTIONS = ("A gunshot with speech", "A human scream with speech", "Speech alone")


def assets():
    MODEL.mkdir(exist_ok=True)
    for name, (repo, sha) in FILES.items():
        dest = MODEL / name
        path = dest
        if not dest.exists():
            path = dest.with_suffix(dest.suffix + ".partial")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "-C",
                    "-",
                    "--retry",
                    "3",
                    f"https://huggingface.co/{repo}/{name}",
                    "-o",
                    str(path),
                ],
                check=True,
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Checksum mismatch for {name}")
        if path != dest:
            path.replace(dest)


def training_set():
    frames = np.load(frame_file("train", "mulaw"), mmap_mode="r")[::6]
    train = moments(frames).reshape(len(frames), -1)
    speech = np.load(OUT / "speech_train.npy")
    x = np.concatenate([train, speech])
    y = np.r_[[CLASSES.index(s) for s in training_labels()], np.full(len(speech), 2)]
    assert np.bincount(y).tolist() == [180, 180, 60]
    return x, y


def external_set():
    x = np.load(OUT / "external_mulaw.npy", mmap_mode="r")[:, 0]
    return np.vstack(
        (moments(x).reshape(len(x), -1), np.load(OUT / "speech_check.npy"))
    )


def fit():
    """Learn continuous mixing weights from training audio only."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    x, y = training_set()
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(alpha=100, class_weight="balanced", max_iter=500).fit(
        scaler.transform(x), y
    )
    assert model.n_iter_[0] < model.max_iter
    w = model.coef_.T / scaler.scale_[:, None]
    return w, model.intercept_ - scaler.mean_ @ w


def coefficients(x, params):
    from scipy.special import softmax

    w, b = params
    return softmax(x @ w + b, axis=1)


CHOICE_QUESTION = "Which sound is present in this clip?"


def prompt(order=(0, 1, 2), question=None, *, choice_question=CHOICE_QUESTION):
    """Use the model's state boundary, template, candidate codes and readout."""
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    template = SandboxedEnvironment().from_string(
        (MODEL / "decision_template.jinja").read_text()
    )
    cfg = json.loads((MODEL / "decision.json").read_text())

    def tokens(text):
        return tok.encode(text, add_special_tokens=False).ids

    def render(kind, text):
        return tokens(template.render(decision_content=text, decision_part=kind))

    anchors = [tokens(word) for word in ANCHORS]
    assert all(len(row) == 2 for row in anchors)

    def state(word):
        content = json.dumps({"state": {"background": word}})[:-1]
        return render("state", content)

    start = state(ANCHORS[0])
    slot = start.index(anchors[0][0])
    for a, word in zip(anchors, ANCHORS, strict=True):
        assert start[:slot] + a + start[slot + 2 :] == state(word)
    codes = cfg["labels"]["choice"][:3]
    choices = [
        dict(code=code, label=CLASSES[k], meaning=OPTIONS[k])
        for code, k in zip(codes, order, strict=True)
    ]
    fields = dict(question=choice_question, options=choices)
    if question is not None:
        q_ids = tokens(question)
        special = {
            i for i, token in tok.get_added_tokens_decoder().items() if token.special
        }
        if not question.strip() or len(q_ids) > 128 or special.intersection(q_ids):
            raise ValueError("Use a short plain-text yes/no question")
        codes = cfg["labels"]["noul"]
        meanings = ["No, the condition does not hold.", "Yes, the condition holds."]
        fields = dict(
            question=question,
            options=[
                dict(code=c, label=label, meaning=m)
                for c, label, m in zip(
                    codes, cfg["noul_options"], meanings, strict=True
                )
            ],
        )
    end = render("question", ", " + json.dumps(fields)[1:])
    ids = start + [cfg["state_end_token_id"]] + end
    assert ids[-1] == cfg["readout_token_id"] == 100
    candidates = [tokens(c) for c in codes]
    assert all(len(c) == 1 for c in candidates)
    return ids, slot, anchors, [c[0] for c in candidates]


def reader(model, order=(0, 1, 2), question=None, *, choice_question=CHOICE_QUESTION):
    """Return the question-specific decision head and the initial text basis."""
    import mlx.core as mx

    ids, slot, anchors, labels = prompt(
        order, question, choice_question=choice_question
    )
    embed = model.model.embed_tokens
    text = embed(mx.array([ids]))
    basis = embed(mx.array(anchors)).astype(mx.float32).reshape(3, -1)

    def forward(vectors):
        audio = vectors.reshape(-1, 2, text.shape[-1]).astype(text.dtype)
        h = mx.broadcast_to(text, (len(audio), text.shape[1], text.shape[-1]))
        h = mx.concatenate((h[:, :slot], audio, h[:, slot + 2 :]), axis=1)
        # A single question uses full bidirectional attention. MLX-LM's
        # generation entry point would apply a causal mask.
        for layer in model.model.layers:
            h = layer(h, mask=None)
        logits = model.lm_head(model.model.norm(h[:, -1:]))[:, 0, labels].astype(
            mx.float32
        )
        return logits

    return forward, basis


def decide(model, weights, order=(0, 1, 2)):
    import mlx.core as mx

    forward, basis = reader(model, order)
    results = []
    for start in range(0, len(weights), 4):
        batch = mx.array(weights[start : start + 4], dtype=mx.float32)
        logits = forward(batch @ basis)
        probs = mx.softmax(logits, axis=-1)
        mx.eval(probs)
        results.append(np.array(probs)[:, np.argsort(order)])
        if start % 40 == 0:
            print("Decision", start, len(weights), flush=True)
    return np.concatenate(results)


def load():
    from mlx_lm.utils import load_model

    model, config = load_model(MODEL, trust_remote_code=False)
    assert not config["is_causal"] and len(model.model.layers) == 34
    return model


def benchmark():
    params = fit()
    data = external_set()
    weights = coefficients(data, params)
    model = load()
    # Check all endpoint embeddings before the continuous audio run.
    controls = decide(model, np.vstack([np.eye(3), np.full((1, 3), 1 / 3)]))
    print("Text controls and neutral input", controls, flush=True)
    np.testing.assert_array_equal(controls[:3].argmax(1), np.arange(3))
    after = decide(model, weights)
    reordered = decide(model, weights, order=(2, 1, 0))
    labels = np.repeat(np.arange(3), [61, 51, 51])
    rows = []
    for method, values in (
        ("constant", np.broadcast_to(controls[3], after.shape)),
        ("classifier", weights),
        ("decision", after),
        ("reversed_options", reordered),
    ):
        np.testing.assert_allclose(values.sum(1), 1, atol=1e-5)
        pred = values.argmax(1)
        for k, name in enumerate(CLASSES):
            count = np.bincount(pred[labels == k], minlength=3)
            rows.append(
                dict(
                    method=method,
                    event=name,
                    n=count.sum(),
                    gunshot=count[0],
                    screaming=count[1],
                    speech=count[2],
                    correct=count[k],
                    accuracy=count[k] / count.sum(),
                )
            )
        print(method, (pred == labels).sum(), len(labels), flush=True)
    save("audio_decision", rows)


if __name__ == "__main__":
    assets()
    with threadpool_limits(limits=1):
        benchmark()

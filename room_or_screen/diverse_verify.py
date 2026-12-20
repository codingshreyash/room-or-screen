"""Check the split, question schedule, per-clip decisions and paired comparisons."""
import json
import hashlib
from collections import Counter
from math import comb

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .audio import INPUT, LENGTH, normalize, table
from .audio_decision import CHOICE_QUESTION, CLASSES, external_set
from .external_audio import events
from .audio_projection import QUESTION
from .diverse_connector import PATH, WORDS, tasks
from .diverse_inputs import OUT, LABELS, verify as verify_sources
from .layer_verify import read
from .verify import check


def verify_backgrounds():
    # Catch even renamed copies of the same cropped waveform. This cannot
    # identify different encodes or different recordings of the same event.
    def digest(x):
        return hashlib.sha256(np.round(x, 4).astype("<f4").tobytes()).digest()

    prior = {digest(v) for v in events()}
    train, held = set(), set()
    for row in table("diverse"):
        x, sr = sf.read(
            INPUT / row["path"], start=int(row["start"]), frames=LENGTH, dtype="float32"
        )
        assert sr == 16000
        bucket = train if row["split"] == "train" else held
        bucket.add(digest(normalize(x)))
    assert len(train) == 2680 and len(held) == 120
    assert train.isdisjoint(held | prior)
    print("Verified cropped event separation.")


def verify_linear():
    # Refit using double precision and explicit standardization. Counts are
    # equal for the three classes, so uniform weights suffice.
    with np.load(OUT / "train.npz") as z:
        y = z["y"]
        x = z["x"][y < 3, :6144].astype(float)
    mean, scale = x.mean(0), x.std(0)
    x -= mean
    x /= scale
    fit = LogisticRegression(alpha=100, max_iter=500).fit(x, y[y < 3])
    w = fit.coef_.T / scale[:, None]
    bias = fit.intercept_ - mean @ w
    with np.load(OUT / "eval.npz") as z:
        features = np.vstack((external_set(), z["x"][:, :6144]))
    pred = (features @ w + bias).argmax(1)
    with np.load(OUT / "controls.npz") as saved:
        np.testing.assert_array_equal(pred, saved["expanded"].argmax(1))
    np.savez(OUT / "linear.npz", w=w, bias=bias)
    print("Reproduced all 343 expanded linear predictions.")


def verify_training():
    sources = table("diverse")
    verify_sources(sources)
    old = table("sources")
    original = {r["speaker"] for r in old if r["split"] == "check"}
    people = {}
    all_sources = set()
    for name, n, count in [("train", 6440, 56), ("eval", 180, 8)]:
        with np.load(OUT / f"{name}.npz") as data:
            labels, ids, voice = data["y"], data["source"], data["utterance"]
            assert len(labels) == n == len(ids) == len(voice)
            people[name] = {s.split("-")[0] for s in voice}
            assert len(people[name]) == count and original.isdisjoint(people[name])
            assert all_sources.isdisjoint(ids)
            all_sources.update(ids)
            selected = {r["source"]: r["label"] for r in sources if r["split"] == name}
            actual = Counter()
            for key, speaker, k in zip(ids, voice, labels, strict=True):
                if k == 2:
                    assert key == speaker
                else:
                    assert selected[key] == LABELS[k]
                    actual[key] += 1
            assert actual == Counter({k: 2 if name == "train" else 1 for k in selected})
    assert people["train"].isdisjoint(people["eval"])
    trace = json.loads((OUT / "history.json").read_text())
    assert len(trace) == 40
    assert len({row["question"] for row in trace}) == 28
    assert not {QUESTION, CHOICE_QUESTION} & {row["question"] for row in trace}
    n = Counter(np.load(OUT / "train.npz")["y"])
    for i, (task, r) in enumerate(zip(tasks(), trace, strict=True)):
        assert r["question"] == task.text
        assert r["classes"] == [LABELS[k] for k in task.classes]
        assert r["sizes"] == [1 if i >= 28 else n[k] for k in task.classes]
        assert np.isfinite(r["loss"])
    with np.load(PATH) as model:
        weights = model["weights"]
        assert np.isfinite(weights).all() and np.any(weights[len(WORDS) :])


def verify_results():
    history = json.loads((OUT / "history.json").read_text())
    for r, step in zip(read("diverse_training"), history, strict=True):
        assert r["stage"] == step["kind"] and r["question"] == step["question"]
        assert r["answer_order"].split("|") == step["classes"]
        assert list(map(int, r["examples_per_answer"].split("|"))) == step["sizes"]
        check(r, step=step["step"], loss=step["loss"])
    clips = read("diverse_clips")
    assert len(clips) == 343
    matrices, changes, binary = (
        read("diverse"),
        read("diverse_paired"),
        read("diverse_scream"),
    )
    assert (len(matrices), len(changes), len(binary)) == (33, 9, 3)
    with np.load(OUT / "controls.npz") as z:
        system = {
            name: z[name]
            for name in ("original", "expanded", "expanded_rich", "acoustic")
        }
    for name in ("before", "connector", "scream"):
        p = np.load(OUT / f"{name}_scores.npy")
        assert np.isfinite(p).all() and p.min() >= 0
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        system[name] = p
    with np.load(OUT / "eval.npz") as data:
        truth = np.r_[np.repeat([0, 1, 2], [61, 51, 51]), data["y"]]
    for i, row in enumerate(clips):
        external = i < 163
        assert row["split"] == ("external" if external else "audioset")
        assert int(row["clip"]) == (i if external else i - 163)
        assert row["truth"] == CLASSES[truth[i]]
        for name, values in system.items():
            if name == "scream":
                assert row["scream_yes"] == (
                    str(int(values[i, 1] > values[i, 0])) if external else ""
                )
            else:
                assert row[name] == (
                    CLASSES[values[i].argmax()] if i < len(values) else ""
                )
    for r in matrices:
        count = Counter(
            x[r["method"]]
            for x in clips
            if x["split"] == r["split"] and x["truth"] == r["event"]
        )
        n = count.total()
        check(
            r,
            n=n,
            gunshot=count["Gunshot"],
            screaming=count["Screaming"],
            speech=count["Speech"],
            correct=count[r["event"]],
            accuracy=count[r["event"]] / n,
        )
    for r in changes:
        subset = [x for x in clips if x["split"] == r["split"]]
        n = len(subset)
        diff = Counter(
            int(x["connector"] == x["truth"]) - int(x[r["baseline"]] == x["truth"])
            for x in subset
        )
        a, b = diff[1], diff[-1]
        prob = min(
            1.0, 2 * sum(comb(a + b, j) for j in range(min(a, b) + 1)) / 2 ** (a + b)
        )
        check(r, n=n, gains=a, losses=b, delta=(a - b) / n, sign_p=prob)
    for r in binary:
        values = [int(x["scream_yes"]) for x in clips[:163] if x["truth"] == r["event"]]
        a, b = sum(values), values.count(0)
        check(
            r, n=len(values), yes=a, no=b, correct=a if r["event"] == "Screaming" else b
        )
    assert sum(r["truth"] == r["original"] for r in clips[:163]) == 144
    print(
        "Verified training sources, prompts, 343 decisions per model and paired comparisons."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify_training()
        verify_backgrounds()
        verify_linear()
        verify_results()

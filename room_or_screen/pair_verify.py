"""Recount answers from individual rows and check the held-out comparison."""
from collections import Counter
from math import comb

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import table
from .audio_decision import CHOICE_QUESTION, CLASSES
from .audio_projection import QUESTION
from .diverse_connector import DESCRIPTIONS, YES_NO
from .diverse_acoustic import embeddings
from .diverse_eval import test_data, test_labels
from .pair_inputs import FRESH, check_sources
from .diverse_inputs import LABELS, OUT
from .layer_verify import read
from .pair_eval import predictions
from .verify import check


def verify_training():
    history = read("pairs_training")
    with np.load(OUT / "train.npz") as z:
        y, source = z["y"], z["source"]
    prompts = Counter(r["question"] for r in history)
    assert len(history) == 634 and len(prompts) == 28
    assert not {QUESTION, CHOICE_QUESTION} & set(prompts)
    binary = {q.format(d): k for q in YES_NO for k, d in enumerate(DESCRIPTIONS)}
    used = []
    for step, r in enumerate(history, 1):
        assert (
            int(r["step"]) == step
            and float(r["loss"]) >= 0
            and float(r["gradient_norm"]) >= 0
        )
        ids = list(map(int, r["train_rows"].split("|")))
        assert all(0 <= i < len(y) for i in ids)
        used.extend(ids)
        labels = y[ids]
        if r["question"] in binary:
            key = binary[r["question"]]
            answers = ["Yes" if k == key else "No" for k in labels]
            assert r["options"] == "No|Yes" and Counter(answers) == {"Yes": 2, "No": 2}
        else:
            answers = [LABELS[k] for k in labels]
            assert (
                sorted(answers) == sorted(CLASSES)
                and r["options"].split("|") == answers
            )
        assert answers == r["targets"].split("|")
    assert len(set(source[used])) == len(used) == 2056
    assert np.bincount(y[used]).tolist() == [536] * 3 + [56] * 8
    print("Verified 2,056 individual targets and 634 steps.")
    return used


def verify_evidence(used):
    """Recompute the acoustic weights from logits without the connector."""
    from scipy.special import softmax

    with np.load(OUT / "train.npz") as z, np.load(FRESH) as new:
        x = np.vstack((z["x"][used], test_data(), new["x"]))
        targets = np.r_[
            z["y"][used],
            test_labels(),
            [CLASSES.index(r["label"]) for r in table("pairs")],
        ]
    _, raw = embeddings(x)
    weights = softmax(raw.astype(float) / 0.75, axis=1)
    offsets = [0, 2056, 2219, 2399, 2507]
    for j, (r, split) in enumerate(
        zip(
            read("pairs_acoustic"),
            ["training", "external", "audioset", "matched"],
            strict=True,
        )
    ):
        assert r["split"] == split
        ids = np.arange(offsets[j], offsets[j + 1])
        check(
            r,
            n=len(ids),
            top_match=sum(raw[i].argmax() == targets[i] for i in ids),
            target_above_95=sum(weights[i, targets[i]] > 0.95 for i in ids),
        )


def verify_reports():
    fresh = table("pairs")
    check_sources(fresh)
    predicted = predictions()
    clips, prior = read("pairs_clips"), read("diverse_clips")
    assert (len(clips), len(prior)) == (451, 343)
    for i, r in enumerate(clips):
        if i < 343:
            old = prior[i]
            assert all(r[key] == old[key] for key in ("split", "clip", "truth"))
            assert r["linear"] == old["expanded"] and r["start"] == old["connector"]
            assert r["start_yes"] == old["scream_yes"]
        else:
            item = fresh[i - 343]
            assert r["split"] == "matched" and int(r["clip"]) == i - 343
            assert r["truth"] == item["label"] and r["overlap"] == item["overlap"]
        for name, values in predicted.items():
            if name.endswith("_yes"):
                assert r[name] == ("" if 163 <= i < 343 else str(int(values[i])))
            else:
                assert r[name] == CLASSES[values[i]]

    rates, changes, yesno = read("pairs"), read("pairs_changes"), read("pairs_scream")
    assert (len(rates), len(changes), len(yesno)) == (15, 6, 4)
    for r in rates:
        group = [c for c in clips if c["split"] == r["split"]]
        if r["group"] != "all":
            group = [
                c
                for c in group
                if c["truth"] != "Speech"
                and bool(c["overlap"]) == (r["group"] == "multiple")
            ]
            assert len(group) == 36
        correct = Counter(c["truth"] for c in group if c["truth"] == c[r["method"]])
        n = len(group)
        check(
            r,
            n=n,
            correct=correct.total(),
            accuracy=correct.total() / n,
            **{k.lower(): correct[k] for k in CLASSES},
        )
    for r in changes:
        deltas = Counter(
            int(c["trained"] == c["truth"]) - int(c[r["baseline"]] == c["truth"])
            for c in clips
            if c["split"] == r["split"]
        )
        a, b, n = deltas[1], deltas[-1], deltas.total()
        p = min(1, 2 * sum(comb(a + b, j) for j in range(min(a, b) + 1)) / 2 ** (a + b))
        check(r, n=n, gains=a, losses=b, delta=(a - b) / n, sign_p=p)
    for r in yesno:
        counts = Counter(
            (c["truth"] == "Screaming", int(c[r["method"] + "_yes"]))
            for c in clips
            if c["split"] == r["split"]
        )
        check(
            r,
            hits=counts[True, 1],
            misses=counts[True, 0],
            false_alarms=counts[False, 1],
            correct_no=counts[False, 0],
        )
    print("Verified 451 clips, matched subsets, paired differences and scream counts.")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        verify_evidence(verify_training())
        verify_reports()

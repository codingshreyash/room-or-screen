"""Render controlled background, speech and room changes for the cue test."""
from collections import defaultdict
from itertools import batched

import numpy as np
import torch

from .audio import CACHE, stimuli, table
from .channels import channel
from .contrastive_inputs import SETS as PREVIOUS
from .features import Encoder
from .fusion_inputs import verify_inputs
from .layer_features import extract
from .nonlinear_inputs import prepare

OUT = CACHE / "cues"
SETS = {"cues": ("mulaw", "amr"), **PREVIOUS}
CONTROLS = ("cues", "paired")


def train_swaps():
    # Rotate among different event files belonging to the same training speaker.
    by_group = defaultdict(list)
    for r in table("sources"):
        if r["split"] == "train":
            by_group[r["speaker"], r["label"]].append(r["source"])
    replacement = {}
    for ids in by_group.values():
        assert len(ids) >= 2
        replacement.update(zip(ids, ids[1:] + ids[:1], strict=True))
    return [dict(r, background=replacement[r["source"]]) for r in table("train")]


def comparison_pairs(split):
    """Pair two events of one class with distinct voices and rooms."""
    src = {r["source"]: r for r in table(f"{split}/sources")}
    rows = table(f"{split}/test")
    rng = np.random.default_rng(231)
    pairs = []
    for sound in ("Gunshot", "Screaming"):
        indices = np.array(
            [i for i, r in enumerate(rows) if src[r["source"]]["label"] == sound]
        )
        for _ in range(1000):
            rng.shuffle(indices)
            group = indices.reshape(-1, 2)
            if all(
                rows[a]["room"] != rows[b]["room"]
                and src[rows[a]["source"]]["speaker"]
                != src[rows[b]["source"]]["speaker"]
                for a, b in group
            ):
                pairs.extend(group.copy())
                break
        else:
            raise ValueError(split)
    return np.array(pairs)


def conditions(split):
    rows = table(f"{split}/test")
    for pair in comparison_pairs(split):
        for i, j in (pair, pair[::-1]):
            a, b = rows[i], rows[j]
            yield a
            yield dict(a, background=b["source"])
            yield dict(a, voice=b["source"])
            yield dict(a, room=b["room"])


def encode(encoder, split, name, rows, *, references_only=True):
    dest = OUT / f"{name}.npy"
    if dest.exists():
        return
    audio = stimuli(split, assignments=rows, references_only=references_only)
    parts = [
        encoder([channel(x, mode="mulaw") for x in batch])
        for batch in batched(audio, 32)
    ]
    data = np.concatenate(parts, axis=1)
    variants = 1 if references_only else (6 if split == "train" else 34)
    assert data.shape == (7, len(rows) * variants, 2048)
    with dest.with_suffix(".partial").open("wb") as f:
        np.save(f, data)
    dest.with_suffix(".partial").replace(dest)
    print(name, data.shape, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    prepare(PREVIOUS)
    verify_inputs("cues")
    enc = Encoder(
        "mps" if torch.backends.mps.is_available() else "cpu", all_layers=True, depth=7
    )
    encode(enc, "train", "swapped", train_swaps())
    for name in CONTROLS:
        encode(enc, name, name, list(conditions(name)))
    extract(enc, "cues", SETS["cues"], 32)

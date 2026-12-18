"""Suppress recording identity using a training-only classifier and gradient reversal."""
from functools import partial

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from .audio import table
from .contrastive_train import contrastive
from .cue_inputs import OUT, train_swaps
from .fusion_train import LAYERS
from .nonlinear_train import OUT as FITS
from .nonlinear_train import SEEDS, WIDTH, columns, run

STRENGTHS = {"adv10": 0.1, "adv50": 0.5}


def reverse(x, strength):
    """Identity on the forward pass, multiply only the input gradient by -strength."""
    return x.detach() - strength * (x - x.detach())


def training_data():
    a = np.load(OUT / "identity_train.npy", mmap_mode="r")
    features = torch.from_numpy(np.concatenate([a[k - 1] for k in LAYERS], axis=-1))
    return features.reshape(360, 6, -1)


def identities(indices):
    rows = train_swaps()
    files = {r["source"]: r for r in table("sources") if r["split"] == "train"}
    selected = [rows[i] for i in indices]
    ids = sorted({r["source"] for r in selected})
    index = {name: i for i, name in enumerate(ids)}
    assert all(r["background"] in index for r in selected)
    labels = np.asarray([files[name]["label"] for name in ids])
    forbidden = torch.from_numpy(labels[:, None] != labels[None, :])
    pairs = torch.tensor(
        [[index[r["source"]], index[r["background"]]] for r in selected]
    )
    assert not forbidden[pairs[:, 0], pairs[:, 1]].any()
    return pairs, forbidden


def recording_batch(model, hidden, swapped, pairs, indices):
    # Each swap keeps speech, room, codec and TV assignments fixed.
    swapped_h = model[1](model[0](swapped[indices]))
    h = torch.stack([hidden, swapped_h], dim=1).reshape(-1, WIDTH)
    h = F.normalize(h, dim=1) * WIDTH**0.5
    ids = pairs[indices].reshape(-1).repeat_interleave(hidden.shape[1])
    return h, ids


class RecordingHead:
    def __init__(self, indices, fold, mean, scale, *, swapped, strength):
        self.x = (swapped[indices][:, columns(fold)] - mean) / scale
        self.pairs, self.forbidden = identities(indices)
        self.head = nn.Linear(WIDTH, len(self.forbidden), bias=False)
        self.optimizer = torch.optim.AdamW(
            self.head.parameters(), lr=0.01, weight_decay=0.01
        )
        self.strength = strength

    def __call__(self, model, hidden, indices, epoch):
        h, ids = recording_batch(model, hidden, self.x, self.pairs, indices)
        mask = self.forbidden[ids]
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.head(h.detach()).masked_fill(mask, -torch.inf)
            F.cross_entropy(pred, ids).backward()
            self.optimizer.step()
        # Hold the head fixed during the replay model update.
        weight = self.strength * min(1.0, epoch / 4)
        scores = F.linear(reverse(h, weight), self.head.weight.detach())
        return F.cross_entropy(scores.masked_fill(mask, -torch.inf), ids)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if any(not (FITS / f"contrastive-{seed}.npz").exists() for seed in SEEDS):
            run("contrastive", contrastive)
        swapped = training_data()
        for method, strength in STRENGTHS.items():
            print("Training", method, flush=True)
            run(
                method,
                contrastive,
                adversary=partial(RecordingHead, swapped=swapped, strength=strength),
            )

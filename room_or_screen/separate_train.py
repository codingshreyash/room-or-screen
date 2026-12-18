"""Train two recording classifiers with independent gradient scales."""
import argparse
from functools import partial

import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from .adversarial_train import identities, recording_batch, reverse, training_data
from .contrastive_train import contrastive
from .fusion_eval import SOUNDS, training_labels
from .nonlinear_train import WIDTH, columns, run

# In each pair the gunshot penalty comes first.
PENALTIES = {
    "g50s10": (0.5, 0.1),
    "g10s50": (0.1, 0.5),
    "g50s00": (0.5, 0.0),
    "g00s50": (0.0, 0.5),
    "g10s00": (0.1, 0.0),
    "g00s10": (0.0, 0.1),
}


class SeparateHeads:
    def __init__(self, indices, fold, mean, scale, *, swapped, strengths):
        self.x = (swapped[indices][:, columns(fold)] - mean) / scale
        self.pairs, forbidden = identities(indices)
        labels = training_labels()[indices]
        # Start each recording at the same weights as the equal-penalty run.
        initial = nn.Linear(WIDTH, len(forbidden), bias=False).weight.detach()
        self.heads = {}
        for sound, strength in zip(SOUNDS, strengths, strict=True):
            if not strength:
                continue
            ids = self.pairs[labels == sound].unique()
            assert not forbidden[ids[:, None], ids].any()
            local = torch.full((len(forbidden),), -1)
            local[ids] = torch.arange(len(ids))
            head = nn.Linear(WIDTH, len(ids), bias=False)
            with torch.no_grad():
                head.weight.copy_(initial[ids])
            optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
            self.heads[sound] = (local, head, optimizer, strength)

    def __call__(self, model, hidden, indices, epoch):
        h, ids = recording_batch(model, hidden, self.x, self.pairs, indices)
        loss = h.new_zeros(())
        for local, head, optimizer, strength in self.heads.values():
            keep = local[ids] >= 0
            if not keep.any():
                continue
            x, y = h[keep], local[ids[keep]]
            # Normalize by the full batch so dropping a head leaves the
            # other sound's gradient scale unchanged.
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                step = F.cross_entropy(head(x.detach()), y, reduction="sum")
                (step / len(ids)).backward()
                optimizer.step()
            weight = strength * min(1.0, epoch / 4)
            scores = F.linear(reverse(x, weight), head.weight.detach())
            loss = loss + F.cross_entropy(scores, y, reduction="sum") / len(ids)
        return loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", help="Run only the named penalty pairs")
    args = parser.parse_args()
    if set(args.methods) - PENALTIES.keys():
        parser.error(f"choose from {', '.join(PENALTIES)}")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        swapped = training_data()
        for name in args.methods or PENALTIES:
            print("Training", name, flush=True)
            run(
                name,
                contrastive,
                adversary=partial(
                    SeparateHeads, swapped=swapped, strengths=PENALTIES[name]
                ),
            )

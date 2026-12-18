"""Small replay classifiers for ordered and unordered ASR frames."""
import argparse
from functools import partial

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from .audio import table
from .contrastive_train import contrastive
from .evaluate import save
from .nonlinear_train import EPOCHS, OUT, SEEDS, WIDTH, fit_seed
from .temporal_inputs import DIM, frame_file

KERNELS = {"temporal": 3, "pointwise": 1}
ATTENTION = {"attention": 1, "channelwise": WIDTH}


def weighted_stats(z, weights):
    """Weighted population moments across the valid frames of each clip."""
    mean = (weights * z).sum(-2)
    variance = (weights * (z - mean.unsqueeze(-2)).square()).sum(-2)
    # Avoid the singular sqrt gradient on features that are zero for every frame.
    std = variance.clamp_min(1e-16).sqrt().masked_fill(variance == 0, 0)
    return torch.cat((mean, std), dim=-1)


def onset_weights(z, strength):
    """Emphasize rises in the learned features, without a false onset at t=0."""
    rise = (z[..., 1:, :] - z[..., :-1, :]).relu().square().sum(-1, keepdim=True)
    energy = torch.cat((torch.zeros_like(z[..., :1, :1]), rise), dim=-2)
    mass = energy.sum(-2, keepdim=True)
    uniform = 1 / z.shape[-2]
    normalized = torch.where(mass > 0, energy / mass.masked_fill(mass == 0, 1), uniform)
    return (1 - strength) * uniform + strength * normalized


def convolve(x, layer):
    """Stride-one 1D convolution with time before channels, for short CPU batches."""
    k = layer.kernel_size[0]
    if k == 1:
        windows = x
    else:
        padded = F.pad(x, (0, 0, k // 2, k // 2))
        windows = padded.unfold(-2, k, 1).flatten(-2)
    return F.linear(windows, layer.weight.flatten(1), layer.bias)


class TemporalCNN(nn.Module):
    def __init__(self, kernel, dim=DIM, *, scores=0):
        super().__init__()
        self.project = nn.Linear(dim, WIDTH)
        self.first = nn.Conv1d(WIDTH, WIDTH, kernel, padding=kernel // 2)
        self.second = nn.Conv1d(WIDTH, WIDTH, kernel, padding=kernel // 2)
        self.drop = nn.Dropout(0.2)
        self.output = nn.Linear(2 * WIDTH, 1)
        self.attention = None
        if scores:
            if scores not in (1, WIDTH) or kernel != 1:
                raise ValueError(
                    "Attention requires a one-frame model and 1 or 32 scores"
                )
            # Keep the same dropout masks and batch order as the pointwise control.
            with torch.random.fork_rng(devices=[]):
                self.attention = nn.Sequential(
                    nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, scores, bias=False)
                )
                nn.init.zeros_(self.attention[-1].weight)

    def forward(self, x, gunshot=None, *, strength=0.5, gun_weights=None):
        h = F.relu(self.project(x))
        y = F.relu(convolve(h, self.first))
        z = F.relu(h + convolve(y, self.second))
        if self.attention is None:
            if gunshot is not None:
                raise ValueError("Sound routing requires attention for screams")
            hidden = torch.cat([z.mean(-2), z.std(-2, correction=0)], dim=-1)
        else:
            weights = self.attention(z).softmax(dim=-2)
            if gunshot is not None:
                if gun_weights is None:
                    gun_weights = onset_weights(z, strength)
                weights = torch.where(gunshot[..., None, None], gun_weights, weights)
            hidden = weighted_stats(z, weights)
        return hidden, self.output(self.drop(hidden)).squeeze(-1)


def frame_stats(frames, ids):
    # Accumulate in float64 without materializing a second copy of the fold.
    total = torch.zeros(frames.shape[-1], dtype=torch.float64)
    square = torch.zeros_like(total)
    for part in ids.flatten().split(32):
        batch = frames[part].double()
        total += batch.sum((0, 1))
        square += batch.square().sum((0, 1))
    n = ids.numel() * frames.shape[1]
    mean = total / n
    scale = (square / n - mean.square()).clamp_min(1e-16).sqrt()
    return mean.float(), scale.float()


def normalize_frames(frames, ids, mean, scale):
    # Only the current fold needs a standardized copy.
    target = torch.empty(ids.numel(), *frames.shape[1:], dtype=frames.dtype)
    for dest, part in zip(target.split(32), ids.flatten().split(32), strict=True):
        torch.index_select(frames, 0, part, out=dest)
        dest.sub_(mean).div_(scale)
    return target.view(*ids.shape, *frames.shape[1:])


def fit_frames(
    ids,
    seed,
    epochs,
    validation=None,
    *,
    kernel,
    frames,
    scores_per_frame=0,
    routes=None,
    gun_weights=None,
    strength=0.5,
):
    torch.manual_seed(seed)
    mean, scale = frame_stats(frames, ids)
    z = normalize_frames(frames, ids, mean, scale)
    if validation is not None:
        held = normalize_frames(frames, validation, mean, scale)
    model = TemporalCNN(kernel, frames.shape[-1], scores=scores_per_frame)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    targets = torch.tensor([0, 1, 1, 1, 1], dtype=z.dtype)
    loss_fn = nn.BCEWithLogitsLoss(weight=torch.tensor([4.0, 1, 1, 1, 1]) / 1.6)

    def classify(x, index, *, validating=False):
        if routes is None:
            return model(x[index])
        rows = validation if validating else ids
        weights = None if gun_weights is None else gun_weights[rows[index]]
        return model(
            x[index],
            routes[int(validating)][index],
            strength=strength,
            gun_weights=weights,
        )

    scores = []
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(z)).split(45):
            optimizer.zero_grad(set_to_none=True)
            hidden, logits = classify(z, indices)
            loss = loss_fn(logits, targets.expand_as(logits)) + 0.5 * contrastive(
                hidden, logits
            )
            loss.backward()
            optimizer.step()
        if validation is not None and epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                scores.append(
                    torch.cat(
                        [
                            classify(held, slice(i, i + 45), validating=True)[1]
                            for i in range(0, len(held), 45)
                        ]
                    ).numpy()
                )
    if validation is not None:
        return np.stack(scores)
    params = {k: v.numpy() for k, v in model.state_dict().items()}
    return dict(mean=mean.numpy(), scale=scale.numpy(), **params)


def train(method):
    x = np.load(frame_file("train", "mulaw"), mmap_mode="c")
    assert x.shape == (2160, 26, DIM)
    frames = torch.from_numpy(x)
    ids = torch.arange(len(x)).reshape(360, 6)
    files = {r["source"]: r for r in table("sources")}
    speakers = np.array([files[r["source"]]["speaker"] for r in table("train")])
    OUT.mkdir(exist_ok=True)
    if method in ATTENTION:
        trainer = partial(
            fit_frames, frames=frames, kernel=1, scores_per_frame=ATTENTION[method]
        )
    else:
        trainer = partial(fit_frames, frames=frames, kernel=KERNELS[method])
    rows = []
    for seed in SEEDS:
        print(method, seed, flush=True)
        rows.extend(fit_seed(seed, ids, speakers, method, trainer=trainer))
    save(method + "_training", rows)


def prepare_baselines(*, frame_controls=False):
    from .adversarial_train import training_data
    from .nonlinear_train import run
    from .separate_train import PENALTIES, SeparateHeads

    def missing(name):
        return any(not (OUT / f"{name}-{seed}.npz").is_file() for seed in SEEDS)

    if missing("contrastive"):
        run("contrastive", contrastive)
    if frame_controls:
        for method in KERNELS:
            if missing(method):
                train(method)
    elif missing("g50s10"):
        run(
            "g50s10",
            contrastive,
            adversary=partial(
                SeparateHeads, swapped=training_data(), strengths=PENALTIES["g50s10"]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--method", choices=(*KERNELS, *ATTENTION))
    options.add_argument(
        "--baselines", action="store_true", help="Fit missing clip summary models"
    )
    options.add_argument(
        "--controls",
        action="store_true",
        help="Fit missing controls for attention pooling",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.baselines or args.controls:
            prepare_baselines(frame_controls=args.controls)
        else:
            for name in [args.method] if args.method else KERNELS:
                train(name)

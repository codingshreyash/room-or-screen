"""Train a shared acoustic representation before fitting the two audio tokens."""
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from .diverse_inputs import LABELS, OUT

SEEDS = (2701, 2702, 2703)
WIDTH = 192
EPOCHS = 20


def network(d):
    return nn.Sequential(
        nn.Dropout(0.20),
        nn.Linear(d, 384),
        nn.LayerNorm(384),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(384, WIDTH),
        nn.LayerNorm(WIDTH),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(WIDTH, len(LABELS)),
    )


def fit():
    with np.load(OUT / "train.npz") as data:
        x, y = data["x"], data["y"]
    assert x.shape == (6440, 12288)
    mean = x.mean(0, dtype=float).astype("f4")
    scale = x.std(0, dtype=float).clip(0.0001).astype("f4")
    values = torch.from_numpy(((x - mean) / scale).clip(-8, 8))
    labels = torch.from_numpy(y)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    values = values.to(device)
    labels = labels.to(device)
    states = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = network(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.03)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        for epoch in range(EPOCHS):
            for idx in torch.randperm(len(values)).split(128):
                idx = idx.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = net(values[idx])
                loss = nn.functional.cross_entropy(
                    logits, labels[idx], label_smoothing=0.015
                )
                loss.backward()
                optimizer.step()
            schedule.step()
            if (epoch + 1) % 5 == 0:
                print(seed, epoch + 1, round(loss.item(), 4), flush=True)
        states.append(net.cpu().state_dict())
    torch.save(
        dict(mean=torch.from_numpy(mean), scale=torch.from_numpy(scale), states=states),
        OUT / "acoustic.pt",
    )


@torch.inference_mode()
def embeddings(x):
    """Represent each clip once, independently of every question and test label."""
    saved = torch.load(OUT / "acoustic.pt", map_location="cpu", weights_only=True)
    features = (
        (torch.from_numpy(np.ascontiguousarray(x)) - saved["mean"]) / saved["scale"]
    ).clamp(-8, 8)
    all_h, all_logits = [], []
    for state in saved["states"]:
        net = network(x.shape[1])
        net.load_state_dict(state)
        net.eval()
        h = torch.cat([net[:-1](batch) for batch in features.split(128)])
        all_logits.append(net[-1](h))
        all_h.append(nn.functional.normalize(h))
    hidden = torch.cat(all_h, dim=1) / (len(all_h) ** 0.5)
    logits = torch.stack(all_logits).mean(0)
    assert torch.isfinite(hidden).all() and torch.isfinite(logits).all()
    return hidden.numpy(), logits.numpy()


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        fit()

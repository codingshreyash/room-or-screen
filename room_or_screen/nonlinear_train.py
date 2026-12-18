"""Train a small replay classifier without loading any evaluation clips."""
from functools import partial
from time import monotonic

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from torch import nn

from .audio import CACHE, table
from .evaluate import save
from .fusion_eval import SOUNDS, shared_cutoff, training_labels
from .fusion_followup import conservative_limits
from .fusion_train import combined_features
from .layer_train import checkpoint

OUT = CACHE / "nonlinear"
EPOCHS = (4, 8, 16, 32)
SEEDS = (347, 348, 349)
WIDTH = 32


def columns(fold):
    """Keep the reference, common training TV and three other brand groups."""
    return [0, 1] + [2 + k for k in range(4) if k != fold]


def network(dim):
    return nn.Sequential(
        nn.Linear(dim, WIDTH), nn.ReLU(), nn.Dropout(0.2), nn.Linear(WIDTH, 1)
    )


def fit(
    x, seed, epochs, validation=None, *, auxiliary=None, projection=None, adversary=None
):
    # Each row holds the same event, voice and room under five conditions.
    torch.manual_seed(seed)
    mean = x.mean((0, 1))
    scale = x.std((0, 1), correction=0).clamp_min(1e-8)
    z = (x - mean) / scale
    if validation is not None:
        held = (validation - mean) / scale
    if projection is not None:
        remove = projection(scale)
        z = remove(z)
        if validation is not None:
            held = remove(held)
    model = network(z.shape[-1])
    if adversary is not None:
        # Preserve the original initialization, dropout and minibatch sequences.
        with torch.random.fork_rng(devices=[]):
            identity = adversary(mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    targets = torch.tensor([0, 1, 1, 1, 1], dtype=z.dtype)
    loss_fn = nn.BCEWithLogitsLoss(weight=torch.tensor([4.0, 1, 1, 1, 1]) / 1.6)
    scores = []
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(z)).split(45):
            optimizer.zero_grad(set_to_none=True)
            hidden = model[1](model[0](z[indices]))
            logits = model[3](model[2](hidden)).squeeze(-1)
            loss = loss_fn(logits, targets.expand_as(logits))
            if auxiliary is not None:
                loss = loss + 0.5 * auxiliary(hidden, logits)
            if adversary is not None:
                loss = loss + identity(model, hidden, indices, epoch)
            loss.backward()
            optimizer.step()
        if validation is not None and epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                scores.append(model(held).squeeze(-1).numpy())
    if validation is not None:
        return np.stack(scores)
    weight = model[0].weight.detach()
    if projection is not None:
        # The projection is symmetric. Fold it into the first layer for inference.
        weight = remove(weight)
    return dict(
        mean=mean.numpy(),
        scale=scale.numpy(),
        weight=weight.numpy(),
        bias=model[0].bias.detach().numpy(),
        output=model[3].weight.detach().numpy(),
        intercept=model[3].bias.detach().numpy(),
    )


def sound_auc(scores, labels):
    auc = []
    for sound in SOUNDS:
        s = scores[labels == sound]
        y = np.ones_like(s)
        y[:, 0] = 0
        auc.append(roc_auc_score(y.ravel(), s.ravel()))
    return auc


def fit_seed(
    seed,
    x,
    speakers,
    method="mlp",
    auxiliary=None,
    projection=None,
    adversary=None,
    *,
    trainer=fit,
):
    labels = training_labels()
    splits = list(GroupKFold(4).split(np.arange(len(x)), groups=speakers))
    with np.load(checkpoint("mulaw", 7)) as baseline:
        old = baseline["validation"][:, 0]
        limits = baseline["limits"][:, 0, 2]
    result = []
    rows = []
    for fold in range(4):
        begin = monotonic()
        train = x[:, columns(fold)]
        held = np.full((len(EPOCHS), *train.shape[:2]), np.nan)

        def options(indices):
            if auxiliary is None and projection is None and adversary is None:
                return {}
            return dict(
                auxiliary=auxiliary,
                projection=partial(projection, indices)
                if projection is not None
                else None,
                adversary=partial(adversary, indices, fold)
                if adversary is not None
                else None,
            )

        for a, b in splits:
            assert set(speakers[a]).isdisjoint(speakers[b])
            held[:, b] = trainer(train[a], seed, max(EPOCHS), train[b], **options(a))
        assert np.isfinite(held).all()
        auc = np.array([sound_auc(scores, labels) for scores in held])
        pick = int(auc.min(axis=1).argmax())
        for i, epoch in enumerate(EPOCHS):
            rows.append(
                dict(
                    seed=seed,
                    fold=fold,
                    epoch=epoch,
                    gunshot_auc=auc[i, 0],
                    scream_auc=auc[i, 1],
                    selected=int(i == pick),
                )
            )
        params = trainer(train, seed, EPOCHS[pick], **options(np.arange(len(train))))
        common = shared_cutoff(old[fold], held[pick], labels, limits[fold])
        result.append(
            dict(**params, validation=held[pick], preserve=common, epochs=EPOCHS[pick])
        )
        print(
            seed,
            "fold",
            fold,
            "epoch",
            EPOCHS[pick],
            "seconds",
            round(monotonic() - begin, 1),
            flush=True,
        )
    data = {key: np.stack([r[key] for r in result]) for key in result[0]}
    data["conservative"] = conservative_limits(data["validation"])
    assert all(np.isfinite(v).all() for v in data.values())
    dest = OUT / f"{method}-{seed}.npz"
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez(f, **data)
    dest.with_suffix(".partial").replace(dest)
    return rows


def run(method="mlp", auxiliary=None, projection=None, adversary=None):
    OUT.mkdir(exist_ok=True)
    source = {r["source"]: r for r in table("sources")}
    speakers = np.array([source[r["source"]]["speaker"] for r in table("train")])
    x = torch.from_numpy(combined_features("mulaw")).reshape(len(speakers), 6, -1)
    assert tuple(x.shape) == (360, 6, 6144)
    save(
        "nonlinear_training" if method == "mlp" else f"{method}_training",
        [
            r
            for seed in SEEDS
            for r in fit_seed(
                seed, x, speakers, method, auxiliary, projection, adversary
            )
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        run()

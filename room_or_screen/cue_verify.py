"""Check models and replay rates using the independent PyTorch scorer."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .contrastive_verify import key, verify_tables
from .cue_eval import NETWORKS
from .cue_inputs import CONTROLS, OUT, SETS, comparison_pairs
from .fusion_eval import features, records
from .layer_eval import FOLDS
from .verify import check
from .cue_train import differences
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_verify import load_models


def verify_swaps(nets, controls=CONTROLS, source="cue_swaps"):
    # Permute the eight mixes directly, independently of the scoring code.
    swaps = dict(
        event=[1, 0, 7, 6, 5, 4, 3, 2],
        speech=[2, 7, 0, 5, 6, 3, 4, 1],
        room=[3, 6, 5, 0, 7, 2, 1, 4],
    )
    same_event = [5, 4, 3, 2, 1, 0, 7, 6]
    stats = {key(dict(r, channel="mulaw")): r for r in read(source)}
    assert len(stats) == len(nets) * len(controls) * 2 * len(POLICIES)
    for split in controls:
        x = np.load(OUT / f"{split}.npy")
        pairs = comparison_pairs(split)
        original = features(split, "mulaw")[:, pairs.ravel(), 0, :]
        np.testing.assert_allclose(original, x[:, ::4, :], rtol=1e-4, atol=1e-5)
        rows = records(split)
        labels = np.array([rows[i]["label"] for i, j in pairs])
        data = np.concatenate([x[k] for k in (1, 2, 5)], axis=1).reshape(
            len(pairs), 8, 6144
        )
        for sound in np.unique(labels):
            inputs = torch.as_tensor(data[labels == sound], dtype=torch.float64)
            for (method, seed), params in nets.items():
                p = {
                    k: torch.as_tensor(v, dtype=torch.float64)
                    for k, v in params.items()
                }
                z = (inputs[None] - p["mean"][:, None, None, :]) / p["scale"][
                    :, None, None, :
                ]
                h = torch.relu(
                    torch.einsum("fbtd,fwd->fbtw", z, p["weight"])
                    + p["bias"][:, None, None, :]
                )
                y = (
                    torch.einsum("fbtw,fw->fbt", h, p["output"][:, 0])
                    + p["intercept"][:, None]
                )
                unit = torch.nn.functional.normalize(h, dim=-1).transpose(1, 2)
                sim = unit @ unit[:, same_event].transpose(-2, -1)
                hit = sim == sim.max(-1, keepdim=True).values
                retrieval = hit.diagonal(dim1=-2, dim2=-1) / hit.sum(-1).double()
                norm = (y - y.mean((1, 2), keepdim=True)) / y.std(
                    (1, 2), correction=0, keepdim=True
                )
                for policy in POLICIES:
                    row = stats[split, "mulaw", sound, method, seed, policy]
                    dec = y > p[policy][:, None, None]
                    check(
                        row,
                        retrieval=retrieval[FOLDS].mean().item(),
                        same_event_r=(norm * norm[:, :, same_event])[FOLDS]
                        .mean()
                        .item(),
                    )
                    for name, order in swaps.items():
                        flip = (dec != dec[:, :, order])[FOLDS].double().mean().item()
                        shift = (norm - norm[:, :, order]).abs()[FOLDS].mean().item()
                        check(row, **{name + "_flip": flip, name + "_shift": shift})
    print(
        f"Verified {len(stats)} swap diagnostics and original references.", flush=True
    )


def verify():
    nets = {
        (method, seed): params
        for method in NETWORKS
        for seed, params in load_models(method).items()
    }
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("layer7", "", "standard"): old["limits"][:, 0, 2]}
    delta = differences().numpy().astype(float)
    for (name, seed), params in nets.items():
        for policy in POLICIES:
            cuts[name, seed, policy] = params[policy]
        if name == "remove_all":
            for scale, w in zip(params["scale"], params["weight"], strict=True):
                # No training swap should reach the first hidden layer.
                assert np.max(np.abs((delta / scale) @ w.T)) < 1e-4
    verify_swaps(nets)
    totals = {key(r): r for r in read("cues")}
    groups = {(key(r), int(r["fold"])): r for r in read("cue_folds")}
    prior = {
        key(r): r
        for r in read("contrastive")
        if r["method"] in ("layer7", "contrastive")
    }
    changes = read("cue_changes")
    assert (len(totals), len(groups), len(prior), len(changes)) == (342, 1368, 98, 864)
    verify_tables(nets, cuts, SETS, totals, groups, prior, changes)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

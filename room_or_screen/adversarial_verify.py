"""Recompute single-clip decisions, swap diagnostics and matched detection results."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .adversarial_inputs import EVALUATION, SWAPS
from .adversarial_train import STRENGTHS
from .contrastive_verify import key, verify_tables
from .cue_verify import verify_swaps
from .layer_eval import FOLDS
from .layer_train import checkpoint
from .layer_verify import read
from .nonlinear_eval import POLICIES
from .nonlinear_verify import load_models
from .verify import check


def verify_adjustments(
    split,
    path,
    data,
    labels,
    cuts,
    *,
    source="adversarial_diagnostic",
    methods=STRENGTHS,
):
    if path != "mulaw":
        return
    rows = [r for r in read(source) if r["split"] == split]
    assert len(rows) == len(methods) * 6
    for (method, seed), scores in data.items():
        if method not in methods:
            continue
        before = (
            data["contrastive", seed]
            > cuts["contrastive", seed, "preserve"][FOLDS, None]
        )
        margins = scores - cuts[method, seed, "preserve"][FOLDS, None]
        limits = []
        for label in np.unique(labels):
            mask = labels == label
            n = before[1][:, mask].sum()
            limits.append(np.sort(margins[1][:, mask].ravel())[-n])
        shift = min(limits)
        for r in rows:
            if (r["method"], r["seed"]) != (method, seed):
                continue
            mask = labels == r["event"]
            count = before[0][:, mask].sum()
            check(
                r,
                test_label_shift=shift,
                must_exceed_for_fewer_fp=np.sort(margins[0][:, mask].ravel())[-count],
                before_fp=before[0][:, mask].mean(),
                before_detection=before[1][:, mask].mean(),
                after_fp=(margins[0][:, mask] >= shift).mean(),
                after_detection=(margins[1][:, mask] >= shift).mean(),
            )


def verify():
    nets = {
        (method, seed): params
        for method in ("contrastive", *STRENGTHS)
        for seed, params in load_models(method).items()
    }
    with np.load(checkpoint("mulaw", 7)) as old:
        cuts = {("layer7", "", "standard"): old["limits"][:, 0, 2]}
    for name, params in nets.items():
        for policy in POLICIES:
            cuts[(*name, policy)] = params[policy]
    verify_swaps(nets, SWAPS, "adversarial_swaps")
    totals = {key(r): r for r in read("adversarial")}
    groups = {(key(r), int(r["fold"])): r for r in read("adversarial_folds")}
    prior = {
        key(r): r for r in read("cues") if r["method"] in ("layer7", "contrastive")
    }
    changes = read("adversarial_changes")
    assert (len(totals), len(groups), len(prior), len(changes)) == (
        418,
        1672,
        126,
        1056,
    )
    verify_tables(
        nets, cuts, EVALUATION, totals, groups, prior, changes, extra=verify_adjustments
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        verify()

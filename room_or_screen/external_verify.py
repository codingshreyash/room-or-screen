"""Independently score all external clips using the original PyTorch network."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .audio import table
from .external_audio import OUT
from .external_eval import NETS, SEEDS, RULES
from .fusion_eval import SOUNDS
from .hybrid_verify import score_native
from .layer_eval import FOLDS
from .layer_verify import read
from .sound_thresholds import DIRECTORY
from .verify import check


def verify():
    train = {r["speaker"] for r in table("sources") if r["split"] == "train"}
    test = [r for r in table("sources") if r["split"] == "check"]
    assert train.isdisjoint(r["speaker"] for r in test)
    assert len({r["utterance"] for r in test}) >= 112
    assert len({r["sha256"] for r in table("range")}) == 61
    reported = read("external")
    assert len(reported) == 192
    nets = {}
    for seed in SEEDS:
        with np.load(NETS / f"frequency-{seed}.npz") as model:
            nets["frequency", seed] = dict(model)
    p = nets["frequency", 347]
    with np.load(DIRECTORY / "cutoffs.npz") as data:
        cuts = dict(data)
    for codec in ("mulaw", "amr"):
        x = np.load(OUT / f"external_{codec}.npy", mmap_mode="c")
        amp = np.load(OUT / f"bands_{codec}.npy")
        summaries = []
        for a in x:
            z = torch.from_numpy(a).double().view(34, 26, 3, 1024)
            summaries.append(
                torch.cat((z.mean(1), z.std(1, correction=0)), dim=-1).flatten(1)
            )
        h = torch.stack(summaries)
        route = np.empty((2, len(FOLDS), len(x)), bool)
        for f in range(4):
            group = np.flatnonzero(FOLDS == f)
            flags = (
                h @ torch.from_numpy(p["route_weight"][f]) + p["route_bias"][f] > 0
            ).numpy()
            route[0, group] = flags[:, 0]
            route[1, group] = flags[:, group + 1].T
        scores = score_native(x, nets, route, None, bands=amp)
        for seed in SEEDS:
            for rule in RULES:
                limits = cuts[f"{rule}_{seed}"][FOLDS]
                raw = scores["frequency", seed]
                margins = raw - np.where(route, limits[:, 0, None], limits[:, 1, None])
                folds = np.stack([margins[0, FOLDS == f][0] for f in range(4)])
                for event, idx in zip(
                    SOUNDS, (slice(0, 61), slice(61, None)), strict=True
                ):
                    flags = {
                        ("direct", str(i)): a[idx] > 0 for i, a in enumerate(folds)
                    }
                    flags.update(
                        {
                            ("direct", "combined"): folds[:, idx].mean(0) > 0,
                            ("matched_reference", "matched"): margins[0, :, idx] > 0,
                            ("simulation", "combined"): margins[1, :, idx] > 0,
                            ("simulation_rank", "matched"): margins[1, :, idx]
                            > margins[0, :, idx],
                        }
                    )
                    for r in reported:
                        if (r["codec"], int(r["seed"]), r["event"], r["rule"]) != (
                            codec,
                            seed,
                            event,
                            rule,
                        ):
                            continue
                        a = flags.pop((r["source"], r["fit"]))
                        check(
                            r, recordings=a.shape[-1], comparisons=a.size, rate=a.mean()
                        )
                        if r["source"] != "simulation_rank":
                            check(r, called_tv=a.sum())
                    assert not flags
        print(
            "Verified",
            codec,
            len(x) * 34,
            "clips, all seeds and both thresholds",
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()

"""Evaluate recording sensitivity and replay detection with training cutoffs."""
from threadpoolctl import threadpool_limits

from .contrastive_eval import report
from .cue_diagnostic import diagnose
from .cue_inputs import SETS
from .cue_train import REMOVALS
from .evaluate import save
from .fusion_eval import features
from .fusion_followup import diagnostic
from .layer_eval import predict
from .nonlinear_eval import neural_models
from .nonlinear_train import SEEDS

NETWORKS = ("contrastive", *REMOVALS)


def retrospective(split, fits):
    """Find one common offset using test labels, never for the fixed evaluations."""
    for seed in SEEDS:
        old = fits["contrastive", seed, "preserve"]
        for method in REMOVALS:
            candidate = fits[method, seed, "preserve"]
            for row in diagnostic(split, old, candidate):
                yield dict(
                    method=method,
                    seed=seed,
                    **{
                        k.replace("layer7_", "before_").replace("joint_", "after_"): v
                        for k, v in row.items()
                    },
                )


def run():
    save(
        "cue_swaps",
        [r for method in NETWORKS for seed in SEEDS for r in diagnose(method, seed)],
    )
    totals, groups, differences, shifts = [], [], [], []
    for split, paths in SETS.items():
        for path in paths:
            x = features(split, path)
            fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
            for name in NETWORKS:
                fits.update({(m, s, p): f for m, s, p, f in neural_models(x, name)})
            if path == "mulaw":
                shifts.extend(retrospective(split, fits))
            report(
                split,
                path,
                fits,
                REMOVALS,
                ("layer7", "contrastive"),
                totals,
                groups,
                differences,
            )
    save("cue_diagnostic", shifts)
    save("cues", totals)
    save("cue_folds", groups)
    save("cue_changes", differences)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

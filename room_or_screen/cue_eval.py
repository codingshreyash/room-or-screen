"""Evaluate recording sensitivity and replay detection with training cutoffs."""
from threadpoolctl import threadpool_limits

from .contrastive_eval import report
from .cue_diagnostic import diagnose
from .cue_inputs import CONTROLS, SETS
from .cue_train import REMOVALS
from .evaluate import save
from .fusion_eval import features
from .fusion_followup import diagnostic
from .layer_eval import predict
from .nonlinear_eval import neural_models
from .nonlinear_train import SEEDS

NETWORKS = ("contrastive", *REMOVALS)


def retrospective(split, fits, methods=REMOVALS, *, rows=None, baseline="contrastive"):
    """Find one common offset using test labels, never for the fixed evaluations."""
    for seed in SEEDS:
        old = fits[baseline, seed, "preserve"]
        for method in methods:
            candidate = fits[method, seed, "preserve"]
            for row in diagnostic(split, old, candidate, rows=rows):
                yield dict(
                    method=method,
                    seed=seed,
                    **{
                        k.replace("layer7_", "before_").replace("joint_", "after_"): v
                        for k, v in row.items()
                    },
                )


def compare(prefix, methods, sets, controls):
    networks = ("contrastive", *methods)
    save(
        prefix + "_swaps",
        [
            r
            for method in networks
            for seed in SEEDS
            for r in diagnose(method, seed, controls)
        ],
    )
    totals, groups, differences, shifts = [], [], [], []
    for split, paths in sets.items():
        for path in paths:
            x = features(split, path)
            fits = {("layer7", "", "standard"): predict(x, path, "specialist", 7)}
            for name in networks:
                fits.update({(m, s, p): f for m, s, p, f in neural_models(x, name)})
            if path == "mulaw":
                shifts.extend(retrospective(split, fits, methods))
            report(
                split,
                path,
                fits,
                methods,
                ("layer7", "contrastive"),
                totals,
                groups,
                differences,
            )
    save(prefix + "_diagnostic", shifts)
    save("cues" if prefix == "cue" else prefix, totals)
    save(prefix + "_folds", groups)
    save(prefix + "_changes", differences)


def run():
    compare("cue", REMOVALS, SETS, CONTROLS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

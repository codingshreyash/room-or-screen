"""Compare fixed training cutoffs and equal-detection points for all 24 layers."""
import argparse
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .channels import TEST
from .evaluate import PROFILES, rank, save, scores, stimulus_rows
from .followup import matched
from .layer_train import DIRECTORY, checkpoint

LAYERS = range(1, 25)
SETS = {"test": TEST, "fresh": ("mulaw", "band", "amr"), "check": ("mulaw", "band")}
FOLDS = np.array([int(p["fold"]) for p in PROFILES])
PRIMARY = {"band": "mixed", "mulaw": "specialist"}
RECIPES = ("clean", "mixed", "specialist")


@dataclass
class Predictions:
    ref: np.ndarray
    tv: np.ndarray
    cutoff: np.ndarray

    def decisions(self):
        return self.ref > self.cutoff, self.tv > self.cutoff

    def subset(self, ix):
        return Predictions(self.ref[:, ix], self.tv[:, ix], self.cutoff)


def load_features(split, path):
    return np.load(DIRECTORY / f"{split}_{path}.npy", mmap_mode="r").reshape(
        24, len(stimulus_rows(split)), 1 + len(PROFILES), 2048
    )


def predict(features, path, recipe, layer):
    """Apply the original decision rule. Score each TV with its own held-out fit."""
    specialist = recipe == "specialist"
    name = ("mulaw" if path == "amr" else path) if specialist else recipe
    with np.load(checkpoint(name, layer)) as model:
        ref, tv = scores(features[layer - 1], model)
        # As in the telephone test: specialists retain 80% on training
        # validation, while clean and mixed probes default to zero.
        threshold = model["limits"][FOLDS, 0, 2 if specialist else 0]
    return Predictions(ref, tv, threshold[:, None])


def event_indices(split):
    rows = stimulus_rows(split)
    return {
        event: [i for i, r in enumerate(rows) if r["label"] == event]
        for event in ("Gunshot", "Screaming")
    }


def measure(prediction, clean_goal, same_goal):
    fp, tp = prediction.decisions()
    return dict(
        false_alarm=fp.mean(),
        detection=tp.mean(),
        auc=rank(prediction.ref, prediction.tv).mean(),
        clean7_detection=clean_goal / tp.size,
        fp_at_clean7=matched(prediction.ref, prediction.tv, clean_goal),
        same7_detection=same_goal / tp.size,
        fp_at_same7=matched(
            prediction.ref - prediction.cutoff,
            prediction.tv - prediction.cutoff,
            same_goal,
        ),
    )


def sweep(split, path, validation):
    features = load_features(split, path)
    ix = event_indices(split)
    baseline = {kind: predict(features, path, kind, 7) for kind in RECIPES}
    goals = {
        (kind, event): int(pred.subset(indices).decisions()[1].sum())
        for kind, pred in baseline.items()
        for event, indices in ix.items()
    }
    for layer in LAYERS:
        for kind in RECIPES:
            pred = (
                baseline[kind] if layer == 7 else predict(features, path, kind, layer)
            )
            adjusted = None
            if PRIMARY.get(path) == kind:
                adjusted = validation[path][layer - 1, FOLDS, None]
            for event, indices in ix.items():
                stats = measure(
                    pred.subset(indices), goals["clean", event], goals[kind, event]
                )
                stats["train_match_fp"] = stats["train_match_detection"] = ""
                if adjusted is not None:
                    stats["train_match_fp"] = (pred.ref[:, indices] > adjusted).mean()
                    stats["train_match_detection"] = (
                        pred.tv[:, indices] > adjusted
                    ).mean()
                yield dict(
                    split=split,
                    channel=path,
                    event=event,
                    training=kind,
                    layer=layer,
                    cutoff="retain_replays" if kind == "specialist" else "zero",
                    **stats,
                )


def choose(rows):
    picks = []
    for path, kind in PRIMARY.items():
        metric = "fp_at_clean7" if path == "band" else "fp_at_same7"
        eligible = [
            r
            for r in rows
            if r["split"] == "test"
            and r["channel"] == path
            and r["training"] == kind
            and r["event"] == "Gunshot"
            and 1 <= r["layer"] < 7
        ]
        assert sorted(r["layer"] for r in eligible) == list(range(1, 7))
        best = min(eligible, key=lambda r: (r[metric], r["layer"]))
        picks.append(
            dict(channel=path, training=kind, metric=metric, layer=best["layer"])
        )
    return picks


def select():
    """Choose the two candidates without opening fresh or check features."""
    rows = []
    for path, kind in PRIMARY.items():
        x = load_features("test", path)
        ix = event_indices("test")["Gunshot"]
        clean = predict(x, path, "clean", 7).subset(ix)
        same = predict(x, path, kind, 7).subset(ix)
        for layer in range(1, 7):
            pred = predict(x, path, kind, layer).subset(ix)
            stats = measure(
                pred, int(clean.decisions()[1].sum()), int(same.decisions()[1].sum())
            )
            rows.append(
                dict(
                    split="test",
                    channel=path,
                    event="Gunshot",
                    training=kind,
                    layer=layer,
                    **stats,
                )
            )
    picks = choose(rows)
    save("layer_selection", picks)
    print(picks, flush=True)
    return picks


def run(validation):
    selected = select()
    results = []
    for split, channels in SETS.items():
        for path in channels:
            results.extend(sweep(split, path, validation))
            print(split, path, "scored", flush=True)
    assert choose(results) == selected
    save("layers", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--select-only", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.select_only:
            select()
        else:
            with np.load(DIRECTORY / "training_cutoffs.npz") as validation:
                run(validation)

"""Post hoc diagnostic only. Give the cutoff rule both sound and replay labels."""
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import save
from .fusion_eval import SOUNDS, features, records
from .layer_verify import match
from .nonlinear_eval import neural_models
from .separate_eval import SETS, combine
from .separate_train import PENALTIES


def rates():
    parts = defaultdict(list)
    labels = []
    for split in SETS:
        x = features(split, "mulaw")
        labels.extend(r["label"] for r in records(split))
        for method in ("contrastive", *PENALTIES):
            for name, seed, policy, prediction in neural_models(x, method):
                if policy == "preserve":
                    parts[name, seed].append(prediction)
    models = {k: combine(v) for k, v in parts.items()}
    yield from matched_rates(models, labels)


def matched_rates(models, labels, *, anchor="contrastive"):
    for (name, seed), pred in models.items():
        if name == anchor:
            continue
        for event in SOUNDS:
            ix = np.flatnonzero(np.asarray(labels) == event)
            baseline = models[anchor, seed].subset(ix)
            fp, tp = baseline.decisions()
            candidate = pred.subset(ix)
            ref = candidate.ref - candidate.cutoff
            tv = candidate.tv - candidate.cutoff
            # Largest offset that still catches the required number of replays.
            target = int(tp.sum())
            assert target > 0
            offset = np.partition(tv.ravel(), -target)[-target]
            detected = int((tv >= offset).sum())
            assert detected >= target
            after = (ref >= offset).mean()
            # Check the order statistic independently against the empirical ROC.
            np.testing.assert_allclose(after, match(ref, tv, tp.mean()), atol=1e-12)
            yield dict(
                method=name,
                seed=seed,
                event=event,
                sound_label_shift=offset,
                before_fp=fp.mean(),
                after_fp=after,
                before_detection=tp.mean(),
                after_detection=detected / tv.size,
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        save("separate_sound_limits", list(rates()))

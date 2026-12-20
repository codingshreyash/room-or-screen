"""Continue training the two audio tokens through Decision, one loss per clip."""
import hashlib
import json
from itertools import permutations
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import CACHE
from .audio_decision import assets, load
from .diverse_connector import (
    CHOICES,
    DESCRIPTIONS,
    PATH,
    WORDS,
    YES_NO,
    Task,
    coordinates,
)
from .diverse_inputs import OUT, LABELS

RUN = CACHE / "pairs"
FINAL = RUN / "connector.npz"
CHECKPOINT = RUN / "resume.npz"
SEED = 3811
RATE = 0.0006


def schedule(y, sources):
    """Draw one view per event. Never reuse an event across prompts."""
    rng = np.random.default_rng(SEED)
    queues = []
    for k in range(len(LABELS)):
        indices = rng.permutation(np.flatnonzero(y == k))
        _, first = np.unique(sources[indices], return_index=True)
        queues.append(rng.permutation(indices[first]).tolist())
    plan = []
    orders = list(permutations(range(3)))
    for i, text in enumerate(CHOICES):
        for j in range(80):
            order = orders[(i + j) % len(orders)]
            plan.append((Task(text, order, False, True), order, (0, 1, 2)))
    # Cycle over every possible negative in each group of eleven questions.
    for i, template in enumerate(YES_NO):
        for j in range(7):
            for k, name in enumerate(DESCRIPTIONS):
                other = tuple((k + 1 + (14 * i + 2 * j + d) % 10) % 11 for d in (0, 1))
                plan.append(
                    (
                        Task(template.format(name), (*other, k), True, True),
                        (*other, k, k),
                        (0, 0, 1, 1),
                    )
                )
    result = []
    for idx in rng.permutation(len(plan)):
        task, labels, targets = plan[idx]
        rows = [queues[k].pop() for k in labels]
        result.append((task, rows, targets))
    used = [i for _, rows, _ in result for i in rows]
    assert len(result) == 634
    assert len(set(sources[used])) == len(used) == 2056
    return result


def signature(a, weights, batches):
    h = hashlib.sha256()
    for array in (a, weights):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(repr((batches, RATE)).encode())
    return h.hexdigest()


def write(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def train():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    RUN.mkdir(exist_ok=True)
    assets()
    mx.set_cache_limit(256 * 1024**2)
    with np.load(OUT / "train.npz") as data, np.load(PATH) as saved:
        batches = schedule(data["y"], data["source"])
        a, _ = coordinates(data["x"])
        weights = saved["weights"]
    run_id = signature(a, weights, batches)
    model = load()
    n = len(WORDS)
    anchors = mx.array(weights[:n])
    params = {"residual": mx.array(weights[n:])}
    optimizer = optim.Adam(learning_rate=RATE * float(np.std(weights[:n])))
    trace = []
    if CHECKPOINT.exists():
        with np.load(CHECKPOINT) as ck:
            if str(ck["run_id"]) != run_id:
                raise ValueError(
                    "Training inputs changed. Move the old resume.npz aside."
                )
            params = {"residual": mx.array(ck["residual"])}
            optimizer.state = tree_unflatten(
                [(k[4:], mx.array(ck[k])) for k in ck if k.startswith("opt.")]
            )
            trace = json.loads(str(ck["trace"]))
            assert len(trace) == int(ck["opt.step"].item()) <= len(batches)
    print("Starting at", len(trace), "of", len(batches), run_id, flush=True)
    start = monotonic()
    readers = {}
    for step, (task, rows, targets) in enumerate(batches[len(trace) :], len(trace) + 1):
        key = (task.text, None if task.binary else task.classes)
        if key not in readers:
            readers[key] = task.reader(model)
        forward = readers[key]
        batch = mx.array(a[rows])
        target = mx.array(targets, dtype=mx.int32)

        def loss(p):
            tokens = batch[:, :n] @ anchors + batch[:, n:] @ p["residual"]
            logits = forward(tokens)
            return nn.losses.cross_entropy(logits, target, reduction="mean")

        value, grads = mx.value_and_grad(loss)(params)
        norm = mx.linalg.norm(grads["residual"])
        params = optimizer.apply_gradients(grads, params)
        mx.eval(params, optimizer.state, value, norm)
        v, g = value.item(), norm.item()
        if not np.isfinite([v, g]).all():
            raise ValueError(f"Nonfinite loss or gradient at step {step}")
        trace.append(dict(step=step, loss=v, grad=g))
        if step <= 3 or step % 5 == 0 or step == len(batches):
            print(
                "Step",
                step,
                "loss",
                round(v, 5),
                "norm",
                round(g, 6),
                "elapsed",
                round(monotonic() - start, 1),
                "peak GB",
                round(mx.get_peak_memory() / 1e9, 2),
                flush=True,
            )
        if step % 20 == 0 or step == len(batches):
            write(
                CHECKPOINT,
                run_id=run_id,
                trace=json.dumps(trace),
                residual=np.array(params["residual"]),
                **{"opt." + k: np.array(v) for k, v in tree_flatten(optimizer.state)},
            )
    final = np.vstack((weights[:n], np.array(params["residual"])))
    assert np.isfinite(final).all() and not np.array_equal(weights, final)
    write(FINAL, weights=final, run_id=run_id, trace=json.dumps(trace))
    CHECKPOINT.unlink()
    print("Saved", FINAL, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        train()

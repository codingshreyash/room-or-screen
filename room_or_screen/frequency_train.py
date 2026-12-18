"""Weight learned frame features by the decoded audio in each frequency band."""
import argparse

import torch
from threadpoolctl import threadpool_limits

from .frequency_inputs import load_bands
from .hybrid_train import train
from .nonlinear_train import OUT, SEEDS, WIDTH
from .temporal_train import train as train_frames

BANDS = {"frequency": 0.5, "full_band": 1.0, "broadband": 0.5}
CONTROLS = ("pointwise", "flat_gun", "hybrid")


def frequency_weights(amplitude, method):
    """Pool each group across time independently. Never normalize between clips."""
    if method == "broadband":
        amplitude = torch.linalg.vector_norm(amplitude, dim=-1, keepdim=True)
    total = amplitude.sum(-2, keepdim=True)
    uniform = 1 / amplitude.shape[-2]
    w = torch.where(total > 0, amplitude / total.masked_fill(total == 0, 1), uniform)
    if method != "broadband":
        w = w.repeat_interleave(WIDTH // 4, dim=-1)
    strength = BANDS[method]
    return strength * w + (1 - strength) * uniform


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*BANDS, "controls"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.method == "controls":
            for method in CONTROLS:
                if any(not (OUT / f"{method}-{s}.npz").is_file() for s in SEEDS):
                    if method == "pointwise":
                        train_frames(method)
                    else:
                        train(method)
        else:
            train(
                args.method,
                gun_weights=frequency_weights(
                    torch.from_numpy(load_bands("train", "mulaw")), args.method
                ),
            )

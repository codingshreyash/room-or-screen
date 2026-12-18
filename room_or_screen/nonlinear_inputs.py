"""Prepare the small network's inputs. Reuse the prior layer and linear fits."""
import torch

from .features import Encoder
from .fusion_inputs import verify_inputs
from .fusion_train import LAYERS, OUT, train_fusion
from .layer_features import extract
from .layer_train import DIRECTORY, checkpoint, fit_layer

PATHS = {"confirm": ("mulaw", "amr"), "second": ("mulaw",), "reserve": ("mulaw", "amr")}


def prepare(sets=PATHS):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Encoder device", device, flush=True)
    if not (DIRECTORY / "train_mulaw.npy").exists():
        extract(Encoder(device, all_layers=True), "train", ("mulaw",), 32)
    for k in (7, *LAYERS):
        if not checkpoint("mulaw", k).exists():
            print(fit_layer(("mulaw", k)), flush=True)
    OUT.mkdir(exist_ok=True)
    if not (OUT / "mulaw.npz").exists():
        print(train_fusion("mulaw"), flush=True)
    encoder = None
    for split, paths in sets.items():
        verify_inputs(split)
        if any(not (OUT / f"{split}_{path}.npy").exists() for path in paths):
            if encoder is None:
                encoder = Encoder(device, all_layers=True, depth=7)
            extract(encoder, split, paths, 32)


if __name__ == "__main__":
    prepare()

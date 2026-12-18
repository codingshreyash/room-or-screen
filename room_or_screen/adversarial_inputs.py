"""Generate training swaps for every TV and keep evaluation sets out of training."""
import torch
from .cue_inputs import CONTROLS, OUT, SETS, conditions, encode, train_swaps
from .features import Encoder
from .fusion_inputs import verify_inputs
from .layer_features import extract
from .nonlinear_inputs import prepare

EVALUATION = {"adversarial": ("mulaw", "amr"), **SETS}
SWAPS = ("adversarial", *CONTROLS)


if __name__ == "__main__":
    prepare(SETS)
    verify_inputs("adversarial")
    OUT.mkdir(exist_ok=True)
    enc = Encoder(
        "mps" if torch.backends.mps.is_available() else "cpu", all_layers=True, depth=7
    )
    encode(enc, "train", "identity_train", train_swaps(), references_only=False)
    for split in SWAPS:
        encode(enc, split, split, list(conditions(split)))
    extract(enc, "adversarial", EVALUATION["adversarial"], 32)

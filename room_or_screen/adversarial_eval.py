"""Use the same single-clip and controlled swap tests as for feature removal."""
from threadpoolctl import threadpool_limits

from .adversarial_inputs import EVALUATION, SWAPS
from .adversarial_train import STRENGTHS
from .cue_eval import compare


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare("adversarial", STRENGTHS, EVALUATION, SWAPS)

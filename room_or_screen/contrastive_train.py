"""Change only the training loss. Each group contains a reference and four TVs."""
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .nonlinear_train import run


def contrastive(hidden, logits):
    """Two-way InfoNCE with the matched reference as the negative for each TV."""
    z = F.normalize(hidden, dim=-1)
    tv = z[:, 1:]
    positive = tv @ tv.transpose(1, 2)
    negative = tv @ z[:, :1].transpose(1, 2)
    # Exclude each replay's similarity with itself.
    different = ~torch.eye(tv.shape[1], device=tv.device, dtype=torch.bool)
    return F.softplus(((negative - positive) / 0.1)[:, different]).mean()


def ranking(hidden, logits):
    """A separate control that contrasts only the scalar classification scores."""
    return F.softplus(logits[:, :1] - logits[:, 1:]).mean()


METHODS = {"contrastive": contrastive, "ranking": ranking}


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        for method, auxiliary in [("mlp", None), *METHODS.items()]:
            print("Training", method, flush=True)
            run(method, auxiliary)

"""Add new test events to the previous evaluation sets."""
from .nonlinear_inputs import PATHS, prepare

SETS = {"paired": ("mulaw", "amr"), **PATHS}

if __name__ == "__main__":
    prepare(SETS)

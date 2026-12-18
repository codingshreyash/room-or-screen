"""Verify the same decoded audio generated the band values and cached ASR frames."""
from itertools import batched

import numpy as np
import torch

from .audio import EXTRA_SETS, stimuli, table
from .channels import channel
from .features import Encoder
from .frequency_inputs import EDGES, load_bands
from .fusion_train import LAYERS
from .separate_eval import SETS
from .temporal_inputs import frame_file


def native_bands(x):
    """Check the window locations and frequency limits using a centered STFT."""
    signal = torch.from_numpy(x).double()
    spectrum = torch.stft(
        signal,
        n_fft=1280,
        hop_length=1280,
        window=torch.hann_window(1280, dtype=torch.float64),
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    hz = torch.fft.rfftfreq(1280, d=1 / 16000, dtype=torch.float64)
    return torch.stack(
        [
            spectrum[:, (hz >= lo) & (hz < hi)].abs().square().sum(1).sqrt()
            for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True)
        ],
        dim=-1,
    ).numpy()


def assignments(split):
    if split == "train":
        return table("train")
    if split in EXTRA_SETS:
        return table(split + "/test")
    ids = {r["source"] for r in table("sources") if r["split"] == split}
    return [r for r in table("test") if r["source"] in ids]


def verify(encoder):
    checked = 0
    for split, paths in {"train": ("mulaw",), **SETS}.items():
        rows = assignments(split)
        locations = np.array([0, len(rows) // 2, len(rows) - 1])
        stride = 6 if split == "train" else 34
        ix = (stride * locations[:, None] + np.arange(stride)).ravel()
        clips = list(stimuli(split, assignments=[rows[i] for i in locations]))
        assert len(clips) == len(ix)
        for path in paths:
            x = np.stack([channel(clip, path) for clip in clips])
            np.testing.assert_allclose(
                load_bands(split, path)[ix], native_bands(x), rtol=1e-5, atol=1e-5
            )
            prior = np.load(frame_file(split, path), mmap_mode="r")[ix]
            new = np.concatenate(
                [
                    encoder(np.stack(batch), frame_layers=LAYERS)
                    for batch in batched(x, 24)
                ]
            )
            diff = np.linalg.norm((prior - new).reshape(len(ix), -1), axis=1)
            error = (diff / np.linalg.norm(prior.reshape(len(ix), -1), axis=1)).max()
            assert error < 1e-4, (split, path, error)
            checked += len(ix)
            print(
                split,
                path,
                len(ix),
                "clips, maximum relative frame error",
                error,
                flush=True,
            )
    print("Checked", checked, "decoded clips", flush=True)


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    verify(Encoder(device, all_layers=True, depth=max(LAYERS)))

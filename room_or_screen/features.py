"""Extract the time mean and standard deviation at layer 7 or all 24 encoder layers."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched

import numpy as np
import torch
from transformers import Nemotron3_5AsrForRNNT, NemotronAsrStreamingFeatureExtractor

from .audio import CACHE, INPUT, LENGTH, stimuli
from .channels import channel


class Encoder:
    def __init__(self, device, *, all_layers=False, depth=24):
        torch.set_num_threads(4)
        cfg = json.loads((INPUT / "processor_config.json").read_text())[
            "feature_extractor"
        ]
        self.mel = NemotronAsrStreamingFeatureExtractor(**cfg)
        model = Nemotron3_5AsrForRNNT.from_pretrained(
            INPUT,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        self.net = model.encoder.eval().requires_grad_(False)
        self.all_layers = all_layers
        assert len(self.net.layers) == 24
        if not 1 <= depth <= 24:
            raise ValueError(depth)
        self.depth = depth if all_layers else 7
        self.net.layers = self.net.layers[: self.depth]
        self.net.to(device)
        self.device = device
        self.hidden = []
        for layer in self.net.layers if all_layers else self.net.layers[-1:]:
            layer.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self.hidden.append(output if torch.is_tensor(output) else output[0])

    @torch.inference_mode()
    def __call__(self, x, *, frame_layers=None):
        if frame_layers is not None and (
            not self.all_layers
            or not frame_layers
            or any(not 1 <= k <= self.depth for k in frame_layers)
        ):
            raise ValueError("Requested frame layer is unavailable")
        m = self.mel(
            list(x),
            sampling_rate=16000,
            return_attention_mask=True,
            return_tensors="pt",
        )
        self.hidden.clear()
        out = self.net(
            input_features=m.input_features.to(self.device),
            attention_mask=m.attention_mask.to(self.device),
            num_lookahead_tokens=3,
            use_cache=False,
            return_dict=True,
        )
        mask = out.attention_mask.cpu().bool()
        assert torch.all(mask == mask[0])
        if self.all_layers:
            assert len(self.hidden) == self.depth
            if frame_layers is not None:
                # Keep the time axis and concatenate channels in layer order.
                h = torch.cat([self.hidden[k - 1] for k in frame_layers], dim=-1).cpu()
                self.hidden.clear()
                valid = h[:, mask[0], :]
                assert torch.isfinite(valid).all()
                return valid.numpy()
            h = torch.stack(self.hidden).cpu()
            self.hidden.clear()
            assert torch.allclose(h[-1], out.last_hidden_state.cpu(), atol=1e-5)
            if not mask.all():
                h = h[:, :, mask[0], :]
            y = torch.cat([h.mean(2), h.std(2, correction=0)], dim=-1)
        else:
            h = self.hidden[0].float().cpu()[:, mask[0], :]
            y = torch.cat([h.mean(1), h.std(1, correction=0)], dim=-1)
        assert torch.isfinite(y).all()
        return y.numpy()


def extract(encoder, split, paths):
    t = time.monotonic()
    count = {"train": 2160, "test": 2720, "fresh": 2040, "check": 10880}[split]
    # Allocate once so the largest evaluation set also fits on a 16 GB Mac.
    raw = np.empty((count, LENGTH), dtype="f4")
    for i, wave in enumerate(stimuli(split), 1):
        raw[i - 1] = wave
    assert i == count
    print(split, raw.shape, round(time.monotonic() - t, 1), flush=True)
    for path in paths:
        clock = time.monotonic()
        rows = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            convert = partial(channel, mode=path)
            done = 0
            for block in batched(raw, 320):
                for batch in batched(pool.map(convert, block), 16):
                    rows.append(encoder(batch))
                done += len(block)
                if done % 640 == 0:
                    print(path, done, round(time.monotonic() - clock, 1), flush=True)
        np.save(CACHE / f"{split}_{path}.npy", np.concatenate(rows))
        print("complete", split, path, round(time.monotonic() - clock, 1), flush=True)


if __name__ == "__main__":
    enc = Encoder("mps" if torch.backends.mps.is_available() else "cpu")
    for arg in sys.argv[1:]:
        split, *paths = arg.split(",")
        extract(enc, split, paths)

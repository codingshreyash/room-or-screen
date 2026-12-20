"""Read new background recordings. Keep all audio in the local cache."""
import hashlib
import io
import struct
import subprocess
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly

from .audio import CACHE, LENGTH, normalize, speeches, table, tv_filters
from .channels import channel
from .features import Encoder
from .frequency_inputs import bands
from .fusion_train import LAYERS
from .temporal_inputs import moments

OUT = CACHE / "physical"
GUNS = "https://zenodo.org/records/7004819/files/edge-collected-gunshot-audio.zip"
HUMAN = "https://www.openslr.org/resources/99/NonverbalVocalization.tgz"
DIGEST = "9ee37de4b29604565856420c3f948c88b841268fa3ccdcaf5d985461795613cf"


def member(data, name):
    """Decode one ZIP local file record fetched with HTTP Range."""
    sig, _, flags, method, _, _, _, _, _, n, extra = struct.unpack_from(
        "<4s5H3I2H", data
    )
    if sig != b"PK\x03\x04" or flags & 1 or method != 8:
        raise ValueError("Expected a deflated ZIP member")
    if data[30 : 30 + n].split(b"/")[-1] != name.encode():
        raise ValueError("Unexpected archive member")
    return zlib.decompress(data[30 + n + extra :], -15)


def source(name, url, digest, interval=None):
    path = OUT / name
    if path.is_file():
        raw = path.read_bytes()
    else:
        cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", "300"]
        if interval:
            start, stop = interval
            cmd += ["-r", f"{start}-{stop-1}", "--max-filesize", str(stop - start)]
        raw = subprocess.check_output([*cmd, url])
        if interval:
            raw = member(raw, name)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected audio checksum for {name}")
    if not path.is_file():
        path.write_bytes(raw)
    return path


def window(file, center=None):
    """Read mono audio and take a centered window, with silence at short ends."""
    x, sr = sf.read(file, dtype="float32", always_2d=True)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Missing or invalid audio")
    x = resample_poly(x.mean(1), 16000, sr)
    middle = len(x) // 2 if center is None else center
    if not 0 <= middle < len(x):
        raise ValueError("Center outside recording")
    left = middle - LENGTH // 2
    x = np.pad(x, (max(0, -left), max(0, left + LENGTH - len(x))))
    return normalize(x[max(0, left) : max(0, left) + LENGTH])


def shot(row):
    path = source(
        row["file"], GUNS, row["sha256"], (int(row["start"]), int(row["stop"]))
    )
    return window(path, int(row["shot_16k"]))


def events():
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        guns = list(pool.map(shot, table("range")))
    with tarfile.open(source("human.tgz", HUMAN, DIGEST)) as t:
        names = sorted(
            n for n in t.getnames() if "/screaming/" in n and n.endswith(".wav")
        )
        screams = [window(io.BytesIO(t.extractfile(n).read())) for n in names]
    assert (len(guns), len(screams)) == (61, 51)
    return guns + screams


def voices(split):
    rows = [r for r in table("sources") if r["split"] == split]
    samples = speeches(rows)
    return list(samples.values())


def mix(voice, backgrounds):
    x = np.stack([voice + 10 ** (-6 / 20) * normalize(bg) for bg in backgrounds])
    return x * min(0.05, 0.99 / np.max(abs(x)))


def simulations(x, filters):
    y = np.pad(x, (512, 512), mode="reflect")
    return [x] + [fftconvolve(y, h, mode="valid").astype("f4") for h in filters]


def encoder():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return Encoder(dev, all_layers=True, depth=max(LAYERS))


def extract(enc, audio, codec):
    with ThreadPoolExecutor(4) as pool:
        x = np.stack(list(pool.map(partial(channel, mode=codec), audio)))
    frames = np.concatenate([enc(b, frame_layers=LAYERS) for b in batched(x, 24)])
    return frames, bands(x)


def run():
    sounds = events()
    speech = voices("check")
    assert len(speech) >= len(sounds)
    filters = [h for name, h in tv_filters() if name != "AVS325KS"]
    assert len(filters) == 33
    enc = encoder()
    for mode in ("mulaw", "amr"):
        # Each group is a direct recording followed by 33 simulations.
        path = OUT / f"external_{mode}.npy"
        tmp = path.with_suffix(".partial")
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype="f4", shape=(len(sounds), 34, 26, 3072)
        )
        levels = []
        for start in range(0, len(sounds), 4):
            clips = np.concatenate(
                [
                    mix(speech[i], simulations(sounds[i], filters))
                    for i in range(start, min(start + 4, len(sounds)))
                ]
            )
            frames, amp = extract(enc, clips, mode)
            out[start : start + 4] = frames.reshape(-1, 34, 26, 3072)
            levels.append(amp)
            if start % 20 == 0:
                print(mode, start, len(sounds), flush=True)
        out.flush()
        np.save(
            OUT / f"bands_{mode}.npy", np.concatenate(levels).reshape(-1, 34, 26, 4)
        )
        del out
        tmp.replace(path)
    train = voices("train")
    assert len(train) == 60
    for split, waves in [("train", train), ("check", speech[:51])]:
        audio = [v * min(0.05, 0.99 / abs(v).max()) for v in waves]
        frames, _ = extract(enc, audio, "mulaw")
        np.save(OUT / f"speech_{split}.npy", moments(frames).reshape(len(audio), -1))


if __name__ == "__main__":
    run()

"""Rebuild the paired stimuli from the frozen source and assignment tables."""
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import fftconvolve, firwin2, resample_poly

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
INPUT = CACHE / "input"
LENGTH = 32000
ANCHOR = "AVS325KS"
EXTRA_SETS = {
    "confirm": 384,
    "second": 256,
    "reserve": 80,
    "paired": 240,
    "cues": 80,
    "adversarial": 44,
}


def table(name):
    with (ROOT / "data" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def normalize(x):
    x = x.astype("f4") - x.mean()
    rms = np.sqrt(np.mean(x**2))
    if rms < 1e-6:
        raise ValueError("Silent source")
    return x / rms


def speeches(sources, filename="librispeech-clean.parquet"):
    needed = {r["utterance"]: r["speaker"] for r in sources}
    out = {}
    corpus = pq.ParquetFile(INPUT / filename)
    for batch in corpus.iter_batches(
        batch_size=64, columns=["id", "speaker_id", "audio"]
    ):
        for r in batch.to_pylist():
            if r["id"] not in needed:
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            assert (
                str(r["speaker_id"]) == needed[r["id"]]
                and sr == 16000
                and len(x) >= LENGTH
            )
            start = (len(x) - LENGTH) // 2
            out[r["id"]] = normalize(x[start : start + LENGTH])
    assert set(out) == set(needed)
    return out


def room_filters(manifest="rooms"):
    with ZipFile(INPUT / "Audio.zip") as z:
        for r in table(manifest):
            recording = z.read(r["file"])
            if hashlib.sha256(recording).hexdigest() != r["sha256"]:
                raise ValueError(f"Room response does not match {r['id']}")
            x, sr = sf.read(io.BytesIO(recording))
            assert sr == 32000
            h = resample_poly(x, 1, 2)
            yield r["id"], h / np.linalg.norm(h)


def tv_filters():
    for r in table("profiles"):
        pairs = [
            (float(f), float(v))
            for f, v in r.items()
            if f not in ("name", "brand", "url", "fold")
        ]
        freq, db = np.array(pairs).T
        yield (
            r["name"],
            firwin2(1025, np.r_[0, freq], np.r_[0, 10 ** (db / 20)], fs=16000),
        )
    a = table("anchor")
    hz = [float(r["Hz"]) for r in a]
    db = np.array([float(r[ANCHOR]) for r in a])
    yield ANCHOR, firwin2(1025, hz, 10 ** (db / 20), fs=16000)


def stimuli(split, *, assignments=None, references_only=False):
    """Order within a group is reference, then each candidate TV."""
    training = split == "train"
    prefix = split + "/" if split in EXTRA_SETS else ""
    filename = "libri-validation.parquet" if prefix else "librispeech-clean.parquet"
    sources = {r["source"]: r for r in table(prefix + "sources") if r["split"] == split}
    speech = speeches(sources.values(), filename)
    rooms = dict(room_filters(prefix + "rooms"))
    tv = dict(tv_filters())
    if assignments is None:
        assignments = table("train" if training else prefix + "test")
    for row in assignments:
        key = row["source"]
        if key not in sources:
            continue
        r = sources[row.get("background", key)]
        voice = sources[row.get("voice", key)]
        event, sr = sf.read(
            INPUT / r["path"], start=int(r["start"]), frames=LENGTH, dtype="float32"
        )
        assert sr == 16000 and event.shape == (LENGTH,)
        ir = rooms[row["room"]]
        pad = max(len(ir) + 1024, 4096)
        room = fftconvolve(np.pad(normalize(event), (pad, pad), mode="reflect"), ir)
        first = pad + int(np.argmax(abs(ir)))
        devices = (
            [ANCHOR] + [row[f"fold{i}"] for i in range(4)]
            if training
            else list(tv)[:-1]
        )
        mixes = []
        for dev in ["reference", *devices]:
            if dev == "reference":
                y, start = room, first
            else:
                y, start = fftconvolve(room, tv[dev]), first + 512
            bg = normalize(y[start : start + LENGTH].astype("f4"))
            mixes.append(speech[voice["utterance"]] + 10 ** (-6 / 20) * bg)
        # Preserve the level difference between the voice and the event. Give
        # the reference and every replay the same headroom if a peak is too high.
        peak = max(float(np.max(abs(m))) for m in mixes)
        gain = min(0.05, 0.99 / peak)
        if gain < 0.05:
            print(f"Shared peak adjustment for {key}, gain {gain:.6f}")
        for mix in mixes[:1] if references_only else mixes:
            yield mix * gain

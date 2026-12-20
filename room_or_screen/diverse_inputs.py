"""Build two views of each training event and one view of each test event."""
import io
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from urllib.parse import quote

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import fftconvolve
import soundfile as sf

from .audio import CACHE, INPUT, LENGTH, normalize, room_filters, table
from .channels import channel
from .external_audio import OUT as EXTERNAL, encoder, voices as heldout_voices
from .fetch import EVENTS, FILES, SPEECH, fetch
from .fusion_train import LAYERS
from .temporal_inputs import moments

OUT = CACHE / "diverse"
LABELS = (
    "Gunshot",
    "Screaming",
    "Speech",
    "Alarm",
    "Bark",
    "Cough",
    "Explosion",
    "Laughter",
    "Vehicle horn",
    "Whistling",
    "Whispering",
)
SPEECH_N = {"train": 1080, "eval": 60}
SEED = 2701


def download():
    files = dict(FILES)
    files["libri-validation.parquet"] = (
        SPEECH.replace("/clean/test/", "/clean/validation/"),
        "c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770",
    )
    for row in table("diverse"):
        files[row["path"]] = (EVENTS + quote(row["path"]), row["sha256"])
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, files.items()))


def verify(rows):
    expected = {
        "train": {
            name: (540 if k < 2 else 200) for k, name in enumerate(LABELS) if k != 2
        },
        "eval": dict(Gunshot=60, Screaming=60),
    }
    for name, counts in expected.items():
        if Counter(r["label"] for r in rows if r["split"] == name) != counts:
            raise ValueError("Unexpected event counts")
    for field in ["source", "sha256", "path"]:
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError("Repeated " + field)
    for row in rows:
        assert row["path"].startswith("audio/" + row["split"] + "/")
        assert row["path"].split("/")[-1].rsplit("_", 1)[0] == row["source"]
    # The earlier 420-clip classifier must not have learned any evaluation event.
    old = table("sources")
    for field in ("source", "sha256"):
        train = {r[field] for r in old if r["split"] == "train"}
        assert train.isdisjoint(r[field] for r in rows if r["split"] == "eval")


def voice_pools():
    prior = table("sources")
    unseen = {r["speaker"] for r in prior if r["split"] != "train"}
    old = {r["speaker"] for r in prior if r["split"] == "train"}
    pools = {"train": {}, "eval": {}}
    speakers = {k: set() for k in pools}
    for name in ("librispeech-clean.parquet", "libri-validation.parquet"):
        corpus = pq.ParquetFile(INPUT / name)
        ids = sorted(
            set(map(str, corpus.read(columns=["speaker_id"])["speaker_id"].to_pylist()))
        )
        hold = set(ids[:8]) if name.startswith("libri-") else set()
        for batch in corpus.iter_batches(
            batch_size=64, columns=["id", "speaker_id", "audio"]
        ):
            for row in batch.to_pylist():
                speaker = str(row["speaker_id"])
                if speaker in unseen:
                    continue
                path = "eval" if speaker in hold else "train"
                x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if len(x) < LENGTH:
                    continue
                assert sr == 16000 and x.ndim == 1
                j = (len(x) - LENGTH) // 2
                pools[path][row["id"]] = normalize(x[j : j + LENGTH])
                speakers[path].add(speaker)
    assert speakers["train"].isdisjoint(speakers["eval"] | unseen)
    assert speakers["eval"].isdisjoint(unseen | old)
    assert set(pools["train"]).isdisjoint(pools["eval"])
    print(
        "Speech pools",
        [(name, len(speakers[name]), len(d)) for name, d in pools.items()],
        flush=True,
    )
    return pools


def jobs(rows, split, voice_ids, rooms):
    rng = np.random.default_rng(SEED + (split == "eval"))
    names = sorted(voice_ids)
    rng.shuffle(names)
    events = [r for r in rows if r["split"] == split]
    rng.shuffle(events)
    result = []
    for k, row in enumerate(events):
        for j in range(2 if split == "train" else 1):
            room = rng.choice(rooms) if j else None
            db = int(rng.choice([-9, -6, -3])) if split == "train" else -6
            voice = names[(2 * k + j) % len(names)] if split == "train" else names[k]
            result.append((row, voice, room, db))
    rng.shuffle(names)
    for voice in names[: SPEECH_N[split]]:
        result.append((None, voice, None, 0))
    return result


def stimulus(job, voices, irs):
    row, voice, room, db = job
    mix = voices[voice]
    if row:
        x, sr = sf.read(
            INPUT / row["path"], start=int(row["start"]), frames=LENGTH, dtype="float32"
        )
        assert sr == 16000 and len(x) == LENGTH
        if room:
            ir = irs[room]
            pad = len(ir)
            first = pad + abs(ir).argmax()
            x = fftconvolve(np.pad(x, pad, mode="reflect"), ir)[first : first + LENGTH]
        mix = mix + 10 ** (db / 20) * normalize(x)
    return channel(mix * min(0.05, 0.99 / abs(mix).max()), "mulaw")


def summaries(frames):
    # First 6,144 columns are the exact features used by the previous classifier.
    a = moments(frames).reshape(len(frames), -1)
    peak = np.max(abs(frames - frames.mean(1, keepdims=True)), axis=1)
    delta = np.diff(frames, axis=1).std(1)
    return np.column_stack((a, peak, delta))


def run():
    OUT.mkdir(exist_ok=True)
    rows = table("diverse")
    verify(rows)
    download()
    pools = voice_pools()
    irs = dict(room_filters())
    rooms = sorted(r["id"] for r in table("rooms") if r["split"] == "train")
    enc = encoder()
    speech = heldout_voices("check")[:51]
    control = [channel(v * min(0.05, 0.99 / abs(v).max()), "mulaw") for v in speech]
    extra = np.concatenate(
        [summaries(enc(b, frame_layers=LAYERS)) for b in batched(control, 24)]
    )
    np.testing.assert_allclose(
        extra[:, :6144], np.load(EXTERNAL / "speech_check.npy"), atol=1e-5, rtol=1e-5
    )
    np.save(OUT / "speech_features.npy", extra)
    for split, voices in pools.items():
        items = jobs(rows, split, voices, rooms)
        labels = np.array(
            [LABELS.index(row["label"]) if row else 2 for row, *_ in items]
        )
        source = np.array(
            [row["source"] if row else voice for row, voice, _, _ in items]
        )
        utterance = np.array([voice for _, voice, _, _ in items])
        digest = hashlib.sha256("\n".join(map(str, items)).encode()).hexdigest()
        data = []
        with ThreadPoolExecutor(4) as pool:
            for i, batch in enumerate(batched(items, 24)):
                audio = list(pool.map(lambda job: stimulus(job, voices, irs), batch))
                frames = enc(audio, frame_layers=LAYERS)
                data.append(summaries(frames))
                if i % 20 == 0:
                    print(split, i * 24, len(items), flush=True)
        x = np.concatenate(data)
        assert np.isfinite(x).all() and x.shape == (len(items), 12288)
        np.savez(
            OUT / f"{split}.npz",
            x=x,
            y=labels,
            source=source,
            utterance=utterance,
            digest=digest,
        )
        print(split, x.shape, np.bincount(labels), digest, flush=True)


if __name__ == "__main__":
    run()

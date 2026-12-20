"""Build an additional set of G.711 mixes with matched secondary annotations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import batched
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf

from .audio import EXTRA_SETS, INPUT, LENGTH, normalize, speeches, table
from .audio_decision import CLASSES
from .diverse_inputs import OUT, stimulus, summaries
from .external_audio import encoder, events
from .fetch import EVENTS, fetch
from .fusion_train import LAYERS
from .pair_train import RUN, write

FRESH = RUN / "fresh.npz"


def validate(rows):
    assert len(rows) == 108 and len({r["utterance"] for r in rows}) == 108
    assert len({r["speaker"] for r in rows}) == 8
    for a, b, c in batched(rows, 3):
        assert (a["label"], b["label"], c["label"]) == CLASSES
        assert a["speaker"] == b["speaker"] == c["speaker"]
        assert a["other"] == b["other"] and a["overlap"] == b["overlap"]
        assert a["other"] and a["other"] not in CLASSES
        assert a["overlap"] in ("", a["other"])
        assert not any(
            c[key]
            for key in ("path", "source", "sha256", "crop", "start", "overlap", "other")
        )
    assert Counter(r["label"] for r in rows if r["overlap"]) == {
        k: 18 for k in CLASSES[:2]
    }
    assert all(r["utterance"].split("-")[0] == r["speaker"] for r in rows)
    prior = table("sources") + [
        r for name in EXTRA_SETS for r in table(name + "/sources")
    ]
    assert {r["utterance"] for r in rows}.isdisjoint(r["utterance"] for r in prior)
    known = prior + table("diverse")
    backgrounds = [r for r in rows if r["source"]]
    for key in ("source", "sha256", "path", "crop"):
        values = {r[key] for r in backgrounds}
        assert len(values) == 72 and "" not in values
        assert values.isdisjoint(r.get(key) for r in known)
    for r in backgrounds:
        assert Path(r["path"]).stem.rsplit("_", 1)[0] == r["source"]
        assert 0 <= int(r["start"]) <= int(r["center"]) < int(r["start"]) + LENGTH


def crop_hash(samples):
    return hashlib.sha256(np.round(samples, 4).astype("<f4").tobytes()).hexdigest()


def read_crop(r):
    y, sr = sf.read(
        INPUT / r["path"], start=int(r["start"]), frames=LENGTH, dtype="float32"
    )
    assert sr == 16000 and y.shape == (LENGTH,)
    return crop_hash(normalize(y))


def check_sources(rows):
    validate(rows)
    for split in ("train", "eval"):
        with np.load(OUT / f"{split}.npz") as z:
            used = set(z["utterance"])
            assert used.isdisjoint(r["utterance"] for r in rows)
            speakers = {v.split("-")[0] for v in used}
            current = {r["speaker"] for r in rows}
            if split == "train":
                assert current.isdisjoint(speakers)
            else:
                assert current == speakers
    fresh = {r["crop"] for r in rows if r["source"]}
    assert fresh.isdisjoint(map(read_crop, table("diverse")))
    assert fresh.isdisjoint(map(crop_hash, events()))
    for r in rows:
        if r["source"]:
            assert read_crop(r) == r["crop"]
    print(
        "Checked 72 new backgrounds, 108 separate speech excerpts and eight speakers."
    )


def fingerprint(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def run():
    RUN.mkdir(exist_ok=True)
    rows = table("pairs")
    validate(rows)
    files = {
        r["path"]: (EVENTS + quote(r["path"]), r["sha256"]) for r in rows if r["source"]
    }
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files.items()))
    check_sources(rows)
    voices = speeches(rows, "libri-validation.parquet")
    mixes = [
        stimulus((r if r["source"] else None, r["utterance"], None, -6), voices, {})
        for r in rows
    ]
    enc = encoder()
    x = np.vstack([summaries(enc(b, frame_layers=LAYERS)) for b in batched(mixes, 12)])
    assert x.shape == (108, 12288) and np.isfinite(x).all()
    write(FRESH, x=x, digest=fingerprint(rows))
    print("Extracted 108 new G.711 clips.")


if __name__ == "__main__":
    run()

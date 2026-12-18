"""Verify the independent confirmation clips and extract just the first seven layers."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from .audio import EXTRA_SETS, table
from .fetch import EVENTS, SPEECH, fetch


def verify_inputs(split):
    old = table("sources")
    for prior in EXTRA_SETS:
        if prior == split:
            break
        old += table(prior + "/sources")
    new = table(split + "/sources")
    for field in ("utterance", "source", "sha256"):
        assert {r[field] for r in new}.isdisjoint(r[field] for r in old)
    # The later sets use different speech from the 40 evaluation speakers.
    prior_speakers = (
        table("sources")
        if split in ("reserve", "paired", "cues", "adversarial")
        else old
    )
    assert {r["speaker"] for r in new}.isdisjoint(r["speaker"] for r in prior_speakers)
    assert len(new) == len({r["sha256"] for r in new}) == EXTRA_SETS[split]
    files = {r["path"]: (EVENTS + quote(r["path"]), r["sha256"]) for r in new}
    files["libri-validation.parquet"] = (
        SPEECH.replace("/clean/test/", "/clean/validation/"),
        "c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770",
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files.items()))
    print(f"Verified {len(new)} events and the new speech archive.", flush=True)


if __name__ == "__main__":
    import torch

    from .features import Encoder
    from .layer_features import extract

    verify_inputs("confirm")
    verify_inputs("second")
    encoder = Encoder(
        "mps" if torch.backends.mps.is_available() else "cpu", all_layers=True, depth=7
    )
    print(encoder.device, flush=True)
    extract(encoder, "confirm", ("mulaw", "band", "amr"), 32)
    extract(encoder, "second", ("mulaw",), 32)

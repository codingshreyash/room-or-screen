"""Download and verify the exact model, audio and room files used by the test."""
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from .audio import INPUT, table

ASR = "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/ea30d66debe3740a08b573244286791d423d6b3e/"
SPEECH = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test/0000.parquet"
EVENTS = "https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10/resolve/0370c030af9b9400b6d13da0bd85d8ad197f0203/"
ROOMS = "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip"
FILES = {
    "model.safetensors": (
        ASR + "model.safetensors",
        "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174",
    ),
    "config.json": (
        ASR + "config.json",
        "62d186fd91f518e00e7867500f1f5819225e8ee95ea3e21b546514bf2048e845",
    ),
    "processor_config.json": (
        ASR + "processor_config.json",
        "ec47870f1091ea4f25539208387b45b902c92d0e3f997a30061ef88f73437ab0",
    ),
    "librispeech-clean.parquet": (
        SPEECH,
        "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0",
    ),
    "Audio.zip": (
        ROOMS,
        "648e988c2b12b1df1d92abe78aff441d7cad65bee23dc91f6026d4506a389b70",
    ),
}


def fetch(item):
    name, (url, digest) = item
    dest = (INPUT / name).resolve()
    if not dest.is_relative_to(INPUT.resolve()):
        raise ValueError(name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest
    if not dest.exists():
        path = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "1800",
                url,
                "-o",
                str(path),
            ],
            check=True,
        )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    if path != dest:
        path.replace(dest)


if __name__ == "__main__":
    files = FILES | {
        r["path"]: (EVENTS + quote(r["path"]), r["sha256"]) for r in table("sources")
    }
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(fetch, files.items()))
    print("Verified", len(files), "inputs.")

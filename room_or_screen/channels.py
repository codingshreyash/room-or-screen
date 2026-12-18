"""Pass each two-second mix through one fresh encoder and decoder."""
import os
from ctypes import CDLL, POINTER, c_int, c_short, c_ubyte, c_void_p
from ctypes.util import find_library
from functools import lru_cache

import av
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

FILTER = butter(6, [300, 3400], fs=16000, btype="bandpass", output="sos")
TRAIN = ("clean", "mulaw", "g722", "opus")
TEST = ("band", "mulaw", "g722", "opus", "amr")
PCM = np.dtype(np.int16)


@lru_cache(maxsize=1)
def _amr_library():
    path = os.environ.get("AMRNB_LIB") or find_library("opencore-amrnb")
    if not path:
        raise RuntimeError("Set AMRNB_LIB to the OpenCORE AMR-NB shared library.")
    lib = CDLL(path)
    for name, result, args in [
        ("Encoder_Interface_init", c_void_p, [c_int]),
        (
            "Encoder_Interface_Encode",
            c_int,
            [c_void_p, c_int, POINTER(c_short), POINTER(c_ubyte), c_int],
        ),
        ("Encoder_Interface_exit", None, [c_void_p]),
        ("Decoder_Interface_init", c_void_p, []),
        (
            "Decoder_Interface_Decode",
            None,
            [c_void_p, POINTER(c_ubyte), POINTER(c_short), c_int],
        ),
        ("Decoder_Interface_exit", None, [c_void_p]),
    ]:
        f = getattr(lib, name)
        f.restype = result
        f.argtypes = args
    return lib


def _amr(x):
    lib = _amr_library()
    enc = lib.Encoder_Interface_init(0)
    dec = lib.Decoder_Interface_init()
    if not enc or not dec:
        raise RuntimeError("Could not initialize AMR-NB")
    try:
        # MR122 uses 160 input samples and 32 octets per frame including the header.
        block = c_short * 160
        packet = (c_ubyte * 32)()
        out = np.empty_like(x)
        for i in range(0, len(x), 160):
            n = lib.Encoder_Interface_Encode(
                enc, 7, block.from_buffer(x, i * 2), packet, 0
            )
            if n != 32:
                raise ValueError(f"Unexpected AMR frame length {n}")
            lib.Decoder_Interface_Decode(dec, packet, block.from_buffer(out, i * 2), 0)
        return out
    finally:
        lib.Encoder_Interface_exit(enc)
        lib.Decoder_Interface_exit(dec)


def _roundtrip(x, name, rate):
    enc = av.CodecContext.create(name, "w")
    enc.sample_rate = rate
    enc.format = "s16"
    enc.layout = "mono"
    enc.bit_rate = 16000 if name == "libopus" else 64000
    if name == "libopus":
        enc.options = {
            "application": "voip",
            "frame_duration": "20",
            "vbr": "off",
            "compression_level": "5",
        }
    enc.open()
    dec = av.CodecContext.create(name, "r")
    dec.sample_rate = rate
    dec.layout = "mono"
    dec.format = "s16"
    dec.extradata = enc.extradata
    dec.open()
    frame = av.AudioFrame.from_ndarray(x[None, :], format="s16", layout="mono")
    frame.sample_rate = rate
    packets = enc.encode(frame) + enc.encode(None)
    if name == "libopus" and any(p.size != 40 for p in packets):
        raise ValueError("Unexpected Opus packet")
    samples = [a for p in packets for a in dec.decode(p)] + dec.decode(None)
    y = np.concatenate([a.to_ndarray()[0] for a in samples])
    assert y.dtype == PCM
    if samples[0].sample_rate != rate:
        return resample_poly(y.astype("f4"), rate, samples[0].sample_rate)
    return y


def channel(x, mode):
    if x.shape != (32000,) or not np.isfinite(x).all():
        raise ValueError("Expected two seconds of mono audio")
    if mode == "clean":
        return x
    if mode in ("band", "mulaw", "amr"):
        x = sosfilt(FILTER, x).astype("f4")
        if mode == "band":
            return x
        x = resample_poly(x, 1, 2)
    rate = len(x) // 2
    # Pad both ends to absorb frame delay and startup transients.
    wave = np.pad(x, rate // 10)
    pcm = np.rint(np.clip(wave * 32768, -32768, 32767)).astype(PCM)
    if mode == "amr":
        raw = _amr(pcm)
    else:
        codec = {"mulaw": "pcm_mulaw", "g722": "g722", "opus": "libopus"}[mode]
        raw = _roundtrip(pcm, codec, rate)
    # Peak correlation lag in samples after decoding at the native rate.
    offset = rate // 10 + {"mulaw": 0, "g722": 22, "opus": 69, "amr": 40}[mode]
    y = raw[offset : offset + len(x)].astype("f4") / 32768
    if rate == 8000:
        y = resample_poly(y, 2, 1)
    if y.shape != (32000,) or not np.isfinite(y).all():
        raise ValueError(mode)
    return y

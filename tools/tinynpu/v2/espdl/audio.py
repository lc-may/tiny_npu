"""Speaker TDNN inputs from ESP-DL's public 16 kHz mono WAV examples.

The host front end follows speaker_verification.cpp and dl_fbank.cpp. NumPy
and ESP-DSP FFTs can differ by small floating point rounding errors. The
tensor supplied to the graph is signed INT16 at the model's input exponent.
"""

import subprocess
import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

SAMPLES = {
    "a": "9ca9b083aa23840f3d693fb317756008cff514363d7d826aba4ea64fec283ff4",
    "b": "1eb76616646a50a430a89309bbc3b1985be7faf33900f3ed2997e2f184787d93",
    "c": "c8a43bcfb69787561d8dff8ec443f828c79b2b73f59b93bf49ab777f5b9e3903",
}


def _sample(root, sample):
    if sample not in SAMPLES:
        raise ValueError("Speaker sample must be a, b or c")
    path = Path(f"examples/speaker_verification/main/audio_{sample}.wav")
    source = Path(root) / path
    if source.is_file():
        data = source.read_bytes()
    else:
        # The model-only sparse checkout may omit the speaker examples.
        try:
            data = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{path.as_posix()}"])
        except (OSError, subprocess.CalledProcessError) as exc:
            raise FileNotFoundError(f"Missing ESP-DL speaker sample {source}") from exc
    if sha256(data).hexdigest() != SAMPLES[sample]:
        raise ValueError(f"Unexpected ESP-DL speaker example {source}")
    with wave.open(BytesIO(data)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16-bit PCM at 16 kHz")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2")


def _mel_filters():
    """80 triangular filters spaced on the mel scale from 20 Hz to Nyquist."""

    def mel(hz):
        return 1127.0 * np.log(1.0 + np.float32(hz) / np.float32(700.0))

    bins = mel(np.linspace(0, 8000, 257, dtype=np.float32))[:, None]
    edges = np.linspace(mel(20), mel(8000), 82, dtype=np.float32)
    rising = (bins - edges[:-2]) / np.diff(edges)[:-1]
    falling = (edges[2:] - bins) / np.diff(edges)[1:]
    return np.maximum(0, np.minimum(rising, falling))


def features(g, pcm):
    """Extract quantized log mel features from mono signed 16-bit PCM at 16 kHz."""
    pcm = np.asarray(pcm)
    if pcm.ndim != 1 or pcm.dtype != np.int16 or not pcm.size:
        raise ValueError("Expected nonempty mono int16 PCM")
    (name,) = g.inputs
    batch, frames, channels = g.shapes[name]
    if (batch, channels) != (1, 80) or g.dtypes[name] != "int16" or frames < 1:
        raise ValueError("Expected speaker input [1, frames, 80] int16")
    length = (frames - 1) * 160 + 400
    start = max(0, (pcm.size - length) // 2)
    samples = pcm[start : start + length].astype(np.float32) / 32768.0
    if samples.size < length:
        samples = np.pad(samples, (0, length - samples.size))

    x = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    x = x - x.mean(axis=1, keepdims=True)
    x -= np.float32(0.97) * np.concatenate([x[:, :1], x[:, :-1]], axis=1)
    x *= np.hamming(400).astype(np.float32)
    spectrum = np.fft.rfft(x, n=512).astype(np.complex64)
    power = spectrum.real**2 + spectrum.imag**2
    fbank = np.log(np.maximum(power @ _mel_filters(), np.finfo(np.float32).eps))
    fbank -= fbank.mean(axis=0, keepdims=True)
    (exponent,) = g.exponents[name]
    codes = np.rint(np.ldexp(fbank, -exponent)).clip(-32768, 32767)
    return {name: codes[None].astype(np.int16)}


def example(g, root, sample="a"):
    """Use the public enrollment clip by default. Samples b and c are verification trials."""
    return features(g, _sample(root, sample))

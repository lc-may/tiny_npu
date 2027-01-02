"""Run both speaker TDNNs on the three ESP-DL example WAVs.

    python -B -m dv.npu.v2.audio

Run accelerator regions on the v2 C model and compare every cut with
NumPy. The cosine decisions follow examples/speaker_verification/main/
app_main.cpp. These two trials do not measure speaker verification EER.
"""

import argparse
from pathlib import Path

import numpy as np

from tools.tinynpu.v2.espdl import audio, load, segments
from tools.tinynpu.v2.espdl.inventory import UPSTREAM


def _check_windows(g, frames):
    (src,) = g.inputs
    count = (frames - 1) * 160 + 400
    rng = np.random.default_rng(19)
    pcm = rng.integers(-32768, 32768, count, dtype=np.int16)
    for test, expected in (
        (np.pad(pcm, (11, 12)), pcm),
        (pcm[:-89], np.pad(pcm[:-89], (0, 89))),
    ):
        np.testing.assert_array_equal(audio.features(g, test)[src], audio.features(g, expected)[src])


def _embedding(g, upstream, sample):
    feed = audio.example(g, upstream, sample)
    x = feed[g.inputs[0]]
    y, schedule = segments.execute(g, feed, "p4", check=True)
    embedding = y[g.outputs[0]]
    if x.min() >= 0 or x.max() <= 0 or embedding.min() >= 0 or embedding.max() <= 0:
        raise AssertionError(f"Degenerate speaker input or embedding for {sample}")
    accelerated = sum(row["kind"] != "host" for row in schedule)
    print(
        f"  {sample} nonzero input {np.count_nonzero(x)}/{x.size}, "
        f"embedding {np.count_nonzero(embedding)}/{embedding.size}, "
        f"device nodes {accelerated}/{len(schedule)}"
    )
    # The common positive dequantization scale cancels in cosine similarity.
    vector = embedding.astype(np.float64).ravel()
    return vector / np.linalg.norm(vector)


def test(upstream):
    for seconds in (3, 6):
        path = upstream / f"models/speaker_verification/models/p4/sv_tdnn_tiny_{seconds}s.espdl"
        print(path.name)
        g = load(path)
        if g.shapes[g.inputs[0]] != (1, seconds * 100, 80) or g.shapes[g.outputs[0]] != (1, 512):
            raise AssertionError("Unexpected speaker input or embedding dimensions")
        _check_windows(g, seconds * 100)
        a, b, c = (_embedding(g, upstream, sample) for sample in "abc")
        same, different = a @ b, a @ c
        print(f"  cosine A/B {same:.6f}, A/C {different:.6f}")
        if not (same > 0.25 and different <= 0.25):
            raise AssertionError(f"Incorrect speaker decision for {seconds} s")
    print("PASS 2 TDNN graphs, 6 embeddings and 4 verification decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    test(parser.parse_args().upstream)

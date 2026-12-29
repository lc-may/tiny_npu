"""Shared paths and binary packet helpers for public models and historical evaluations."""
from pathlib import Path
import zlib

REPO_ROOT = Path(__file__).resolve().parents[4]
MODELS_CACHE = REPO_ROOT / 'work/u55'
P1_ROOT = REPO_ROOT / 'work/p1'
STEP05_ROOT = REPO_ROOT / 'work/step05'
REPORTS = REPO_ROOT / 'evaluation/npu/reports'


def packet(folder, filename, offset):
    data = (folder / filename).read_bytes()
    return dict(file=filename, offset=offset, length=len(data), crc=zlib.crc32(data))


def write_vectors(folder, name, cmd, params, image):
    path = folder / (name + '.cmd')
    path.write_bytes(cmd)
    path.with_suffix('.cmd.params').write_bytes(params)
    path.with_suffix('.cmd.rgbx').write_bytes(image)

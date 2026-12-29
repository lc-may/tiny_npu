"""Pinned public INT8 graphs for P1. Keep model binaries in work/."""
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .common import P1_ROOT as ROOT
SOURCES = {
    'mbv3': ('Arm/mobilenet-v3-small-int8-litert', 'ed90ce464dfcd967156919938084adb106ee5c20',
             'mobilenet_v3_small_android_litert_optimized.tflite',
             '6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e'),
    'lite0': ('litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite0',
              'a41ac2f251fb8f9e1f0d8cc12eea427d1c379cbc', 'efficientnet_lite0_int8.tflite',
              'bc2ffe19c1118de0c0c2a9088992da5589722656e0fba81421385300a4a34b16'),
}


def fixture(key):
    repo, commit, file, digest = SOURCES[key]
    path = ROOT/(key+'.tflite')
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and sha256(path.read_bytes()).hexdigest()==digest:
        return path.read_bytes()
    for suffix in ['', '?download=true', '?raw=true']:
        try:
            with urlopen(f'https://huggingface.co/{repo}/resolve/{commit}/{file}'+suffix,timeout=60) as f:
                data = f.read()
            if data[4:8]!=b'TFL3' or sha256(data).hexdigest()!=digest:
                raise ValueError('unexpected TFLite digest')
            path.write_bytes(data)
            print(key,len(data),flush=True)
            return data
        except (OSError,ValueError) as error:
            print(key,error,flush=True)
    raise RuntimeError(key)


if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fixture,SOURCES))

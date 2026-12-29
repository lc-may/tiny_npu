"""Fetch public test fixtures pinned by repository commit and Git blob ID."""
import sys
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .common import MODELS_CACHE as DEST

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE/'models.json').read_text())


def verified(spec, data):
    header = f'blob {len(data)}\0'.encode()
    return (len(data) == spec['bytes'] and data[4:8] == b'TFL3' and
            hashlib.sha1(header + data).hexdigest() == spec['sha'])


def fetch(spec):
    path = DEST/(spec['name']+'.tflite')
    if path.exists() and verified(spec, path.read_bytes()):
        return
    for attempt in range(3):
        url = 'https://raw.githubusercontent.com/{repo}/{commit}/{path}'.format(**spec)
        try:
            with urllib.request.urlopen(url, timeout=55) as response:
                data = response.read()
            if not verified(spec, data):
                raise ValueError('blob ID or TFLite signature mismatch')
            path.write_bytes(data)
            print('verified', path.name, len(data), flush=True)
            return
        except (ValueError, OSError) as e:
            print('attempt', attempt+1, path.name, e, flush=True)
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, MODELS))

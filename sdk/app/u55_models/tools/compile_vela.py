"""Compile the pinned files for Ethos-U55-32 using Arm's bundled reference config."""
import concurrent.futures
import importlib.metadata
import subprocess
import sys
from pathlib import Path

# Allow both python -m sdk.app.u55_models.tools.<module> and script-path execution.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = 'sdk.app.u55_models.tools'

from .fetch import DEST, MODELS, verified

ARGS = ['--config', 'Arm/vela.ini', '--system-config', 'Ethos_U55_High_End_Embedded',
        '--memory-mode', 'Shared_Sram', '--accelerator-config', 'ethos-u55-32',
        '--optimise', 'Performance', '--show-cpu-operations']


def compile_model(spec):
    stem = spec['name']
    path = DEST/(stem+'.tflite')
    if not verified(spec, path.read_bytes()):
        raise ValueError('Run fetch.py for '+stem)
    out = DEST/stem
    out.mkdir(exist_ok=True)
    cmd = [str(Path(sys.executable).parent/'vela'), *ARGS, '--output-dir', stem, path.name]
    with (out/'vela.log').open('w') as fh:
        result = subprocess.run(cmd, cwd=DEST, stdout=fh, stderr=subprocess.STDOUT)
    print(stem, result.returncode, flush=True)
    result.check_returncode()


if __name__ == '__main__':
    if importlib.metadata.version('ethos-u-vela') != '5.3.0':
        raise RuntimeError('Use ethos-u-vela==5.3.0')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_model, MODELS))

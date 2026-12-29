"""Exercise the feasible fixed graphs with the same constants, inputs and output shapes."""
import argparse
import csv

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from audit import REPORTS, save
from probes import OUT, build, cases
from vww import sequence

CODES = {'rgb3_s2':1, 'pw':2, 'pw_s2':2, 'dw3':3, 'dw3_s2':3, 'dense3_c64':14, 'fc':7,
         'add':4, 'relu6':5, 'gap':6, 'concat':9, 'nearest2':8}


def lower(case):
    name, _, _, _, inputs, output, _, _ = case
    code = CODES[name]
    emit, cmd, params, layers = sequence()
    co = output[0][-1]
    h, w, ci = inputs[0][0][1:] if code != 7 else (1, 1, 256)
    x = np.random.default_rng(32).integers(-128, 128, inputs[0][0], dtype=np.int8)
    image = x.tobytes() if ci != 3 else np.pad(x, ((0,0),(0,0),(0,0),(0,1))).tobytes()

    def pick(c, tap):
        kernel = np.zeros((c, 9), dtype=np.int8)
        kernel[:, tap] = 1
        emit(3, h, w, c, c, 2, 0, 0, None, kernel, np.tile([0, 1, 0], (c, 1)))

    if name == 'pw_s2':
        pick(ci, 4)  # PW with stride 2 starts at the even coordinates
        h, w = h//2, w//2
    weights = q = None
    if len(inputs) == 3:
        a = inputs[1][1]
        weights = a.reshape(-1,co).T if code == 3 else a.reshape(co,-1)
        assert inputs[1][2] == 1/128 and not np.any(inputs[2][1])
        q = np.tile([0, 1, 7], (co, 1))
    emit(code, h, w, ci, co, 1, 0, 0, None, weights, q)
    if name in ('rgb3_s2', 'dw3_s2'):
        pick(co, 8)
    return cmd, params, image, x, layers


def run(compare):
    with (REPORTS/'cnn_u55_probes.csv').open() as file:
        rows = list(csv.DictReader(file))
    for row, case in zip(rows, cases(), strict=True):
        name, mode = case[:2]
        assert row['probe'] == name and row['tiny_mapping'] == mode
        if mode == 'gap':
            continue
        data = build(case)
        assert (OUT/(name+'.tflite')).read_bytes() == data
        cmd, params, image, x, layers = lower(case)
        assert len(layers) == (1 if mode == 'one' else 2)
        path = OUT/(name+'.cmd')
        for suffix, blob in [('.cmd',cmd), ('.cmd.rgbx',image), ('.cmd.params',params)]:
            if compare:
                assert path.with_suffix(suffix).read_bytes() == blob
            else:
                path.with_suffix(suffix).write_bytes(blob)
        if not compare:
            continue
        ref = Interpreter(model_content=data, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
        ref.allocate_tensors()
        for t in ref.get_input_details():
            ref.set_tensor(t['index'], x)
        ref.invoke()
        gold = ref.get_tensor(ref.get_output_details()[0]['index']).ravel()
        raw = np.fromfile(path.with_suffix('.cmd.tensors'), dtype=np.int8)
        steps, size, cycles, reads, writes = map(int, path.with_suffix('.cmd.stats').read_text().split())
        assert steps == len(layers) and raw.size == size == sum(layer[1] for layer in layers)
        actual = raw[-layers[-1][1]:][:gold.size]
        d = np.abs(gold.astype(np.int16)-actual)
        row.update(commands=steps, cycles=cycles, read_words=reads, write_words=writes, elements=gold.size,
                   unequal=int(np.count_nonzero(d)), max_lsb=int(d.max()), mae=round(float(d.mean()), 6))
        print(name, steps, cycles, int(d.max()), row['mae'])
    if compare:
        save('cnn_u55_probes.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true')
    run(parser.parse_args().compare)

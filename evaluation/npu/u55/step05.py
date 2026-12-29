"""Native SAME_UPPER checks on VWW and non-square INT8 inputs. No board I/O."""
import argparse
import json
import struct

import numpy as np

from audit import DEST, save
from sdk.app.u55_models.tools.common import packet as packet_for, write_vectors
from vww import BASE, CASES, SLOTS, inputs, lower, sequence

ROOT = DEST.parent/'step05'
SHAPES = [(1, 2), (2, 1), (3, 6), (95, 95), (95, 96), (96, 95), (96, 96), (224, 224)]


def vectors():
    rng = np.random.default_rng(32)
    for h, w in SHAPES:
        for code, ci, co, k in [(1,3,8,27), (3,8,8,9), (14,4,8,36), (12,4,36,0)]:
            name = f'op{code}_{h}x{w}'
            emit, cmd, params, _ = sequence()
            if k:
                weights = rng.integers(-5, 6, (co,k), dtype=np.int8)
                emit(code, h, w, ci, co, 2, -35, 9, None, weights, np.tile([13, 1, 5], (co, 1)),
                     same_upper=True)
            else:
                cmd.extend(struct.pack('<6I6H4B6bH4I', 0x0102000c, SLOTS[0], 0, SLOTS[1], 0, 0,
                                       h, w, ci, co, (h+1)//2, (w+1)//2, h%2, 1, w%2, 1,
                                       -35, -35, 0, -35, -128, 127, 0, 0, 0, 0, 0))
            x = rng.integers(-128,128,(h,w,max(4,ci)),dtype=np.int8)
            yield name, cmd, params, x.tobytes()


def write(name, cmd, params, image):
    write_vectors(ROOT, name, cmd, params, image)


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    for mode in ('offset', 'native'):
        cmd, params, layers, _ = lower(mode)
        for name in CASES:
            image = np.pad(inputs(name), ((0,0),(0,0),(0,1))).tobytes()
            write(mode+'_'+name, cmd, params, image)
    for item in vectors():
        write(*item)


def packet(filename, offset):
    return packet_for(ROOT, filename, offset)


def compare():
    rows = []
    for name, cmd, params, img in vectors():
        path = ROOT/f'{name}.cmd'
        count, size, cycles, reads, writes = map(int, path.with_suffix('.cmd.stats').read_text().split())
        assert path.read_bytes()==cmd and count==1 and size==writes*4
        assert size==path.with_suffix('.cmd.tensors').stat().st_size
        rows.append(dict(test=name, bytes=size, cycles=cycles, reads=reads, writes=writes))
    save('npu_step05_shapes.csv',rows)
    gold, summary = {}, []
    for mode in ('offset', 'native'):
        cmd, params, layers, _ = lower(mode)
        address = struct.unpack_from('<I', cmd, len(cmd)-64+12)[0]
        first = mode+'_'+CASES[0]+'.cmd'
        plan = dict(model=mode, count=len(layers), cmd=packet(first,0x750000),
                    params=packet(first+'.params',0), heads=[dict(address=address,bytes=4,stride=1)], cases=[])
        for name in CASES:
            path = ROOT/f'{mode}_{name}.cmd'
            assert path.read_bytes()==cmd and path.with_suffix('.cmd.params').read_bytes()==params
            data = path.with_suffix('.cmd.tensors').read_bytes()
            count, size, cycles, reads, writes = map(int, path.with_suffix('.cmd.stats').read_text().split())
            assert count==len(layers) and len(data)==size==4*writes
            cursor, outputs = 0, {}
            for tensor, length, _ in layers:
                if tensor is not None:
                    outputs[tensor] = data[cursor:cursor+length]
                cursor += length
            assert cursor==size and len(outputs)==29
            if mode=='offset':
                gold[name]=outputs
            else:
                assert outputs==gold[name], f'Native result mismatch for {name}'
            last = outputs[layers[-1][0]]
            assert len(last)==4
            (ROOT/f'{name}.gold').write_bytes(last)
            plan['cases'].append(dict(name=name,image=packet(path.name+'.rgbx',SLOTS[0]-BASE)))
            summary.append(dict(mode=mode,name=name,commands=count,params=len(params),cycles=cycles,
                                reads=reads,writes=writes,compared=sum(map(len,outputs.values())),
                                logits=' '.join(map(str,struct.unpack('bb',last[:2])))))
        (ROOT/f'{mode}.json').write_text(json.dumps(plan, indent=2)+'\n')
    save('npu_step05_rtl.csv',summary)
    print('PASS 32 shape tests, 5 VWW inputs, 29 matching tensors per input')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--compare', action='store_true')
    compare() if p.parse_args().compare else prepare()

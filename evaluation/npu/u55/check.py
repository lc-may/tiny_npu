"""Sanity checks for these pinned fixtures and current post_overlap configuration."""
import csv
import json
from collections import Counter

from audit import DEST, REPORTS, MODELS, pad_pair, save


def read(name):
    with (REPORTS/f'cnn_{name}.csv').open() as f:
        return list(csv.DictReader(f))


def validate():
    assert pad_pair(96, 3, 2, 1, True) == (0, 1)
    assert pad_pair(97, 3, 2, 1, True) == (1, 1)
    assert pad_pair(96, 3, 1, 1, False) == (0, 0)
    models, nodes = read('u55'), read('u55_nodes')
    assert [r['model'] for r in models] == [s['name'] for s in MODELS] and len(nodes) == 569
    for row in models:
        group = [r for r in nodes if r['model'] == row['model']]
        assert len(group) == int(row['nodes'])
        assert sum(int(r['mac'] or 0) for r in group) == int(row['mac'])
        assert sum(int(r['geometry_ok'] or 0) for r in group) == int(row['matched'])
        assert sum(int(r['mac']) for r in group if r['geometry_ok']=='1') == int(row['matched_mac'])
        assert int(row['matched']) <= int(row['plus_same_upper']) <= int(row['weighted'])
    assert sum(int(r['weighted']) for r in models) == 421
    assert sum(int(r['matched']) for r in models) == 346
    assert sum(int(r['cpu_nodes']) == 0 for r in models) == 8
    probes = read('u55_probes')
    assert all(r['vela_graph']=='ethos-u' for r in probes)
    assert Counter(r['tiny_mapping'] for r in probes) == dict(one=9, rewrite=3, gap=8)
    assert all((r['commands']=='') == (r['tiny_mapping']=='gap') for r in probes)
    assert sum(int(r['elements'] or 0) for r in probes) == 65050
    assert all(int(r['max_lsb'] or 0)<=1 for r in probes)
    vww, per_node = read('vww'), read('vww_nodes')
    assert len(vww) == 10 and len(per_node) == 290
    for r in vww:
        layers = [l for l in per_node if (l['mode'],l['sample']) == (r['mode'],r['sample'])]
        assert len(layers)==29 and sum(int(l['elements']) for l in layers)==int(r['compared_elements'])
        assert sum(int(l['unequal']) for l in layers)==int(r['unequal'])
        if r['mode']=='offset':
            assert r['top1_equal']=='1' and int(layers[-1]['max_lsb'])<=1
    assert sum(int(r['top1_equal']) for r in vww if r['mode']=='symmetric') == 3
    yolo = []
    for v, count in [(5,99),(8,123),(11,140)]:
        path = DEST/'tn'/f'v{v}_224_a0.35_c80_f3_pin_silu.cmd'
        meta = json.loads(path.with_suffix('.json').read_text())
        stats = list(map(int, path.with_suffix('.cmd.stats').read_text().split()))
        assert stats[0] == count == len(meta['nodes']) and stats[1] == 4*stats[4]
        assert meta['fused3'] and meta['pin_input'] and meta['fuse_silu']
        yolo.append(dict(model=path.stem, commands=count, mac=meta['mac'], params=meta['params'],
                         peak_live=meta['peak_live'], checked_bytes=stats[1], cycles=stats[2],
                         read_words=stats[3], write_words=stats[4], ms_at_54MHz=round(stats[2]/54000, 3)))
    save('cnn_yolo_rtl.csv', yolo)
    print('PASS 10 graphs, 20 probes, 10 VWW runs and 3 custom YOLO graphs')


if __name__ == '__main__':
    validate()

"""Produce a single-file, local dashboard. Source CSVs are the authority."""
import json
import csv
from pathlib import Path

from check import REPORTS, read

data = {key:read(key) for key in ('u55','u55_probes','vww','yolo_rtl')}
data['rejects'] = [r for r in read('u55_nodes') if r['geometry_ok']=='0']
for key in ('probes','u55_ops','fpga','board','lite0_rtl','mbv3_rtl'):
    path=REPORTS/f'npu_p1_{key}.csv'
    if path.is_file():
        with path.open(encoding='utf8') as f:
            data[key]=list(csv.DictReader(f))
for key in ('probes','fpga','compare'):
    path=REPORTS/f'npu_p2_{key}.csv'
    if path.is_file():
        with path.open(encoding='utf8') as f:
            data['p2_'+key]=list(csv.DictReader(f))
template = Path(__file__).with_name('dashboard.html.in').read_text(encoding='utf8')
(REPORTS/'cnn_u55.html').write_text(template.replace('__REPORT_DATA__',json.dumps(data,ensure_ascii=False)),
                                  encoding='utf8')

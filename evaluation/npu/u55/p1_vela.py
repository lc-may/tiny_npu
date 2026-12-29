"""Count actual remaining CPU nodes in the two Vela-compiled subgraphs."""
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version

from audit import graph, save, count_string
from compile_vela import ARGS
from p1_models import ROOT, SOURCES, fixture


if __name__=='__main__':
    assert version('ethos-u-vela')=='5.3.0'
    rows=[]
    out=ROOT/'vela'
    out.mkdir(exist_ok=True,parents=True)
    for key in SOURCES:
        _,_,original=graph(fixture(key))
        with (out/(key+'.log')).open('w') as f:
            result=subprocess.run([str(Path(sys.executable).parent/'vela'), *ARGS,
                                  '--output-dir','vela',key+'.tflite'],
                                  cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            log=(out/(key+'.log')).read_text()
            if key!='mbv3' or 'HARD_SWISH' not in log or 'IFM type=FLOAT32' not in log:
                result.check_returncode()
            rows.append(dict(model=key,original_ops=len(original),npu_subgraphs='-',cpu_ops='-',
                             cpu_types='Vela 5.3.0 rejected FLOAT32 HARD_SWISH'))
            continue
        _,_,mapped=graph((out/(key+'_vela.tflite')).read_bytes())
        cpu=[k for k,_ in mapped if k!='ethos-u']
        rows.append(dict(model=key,original_ops=len(original),npu_subgraphs=len(mapped)-len(cpu),
                         cpu_ops=len(cpu),cpu_types=count_string(cpu)))
        print(rows[-1])
    save('npu_p1_vela.csv',rows)

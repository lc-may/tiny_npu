"""Force read/write exclusion on temporary P1 copies. Never touch the FPGA or source RTL."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT/'work/npu_area'
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
with tempfile.TemporaryDirectory(dir=WORK) as tmp:
    base=Path(tmp).relative_to(ROOT)
    rtl=base/'rtl'
    shutil.copytree('rtl/npu',rtl)
    # Synchronous 1RW macro model: hold Q while writing. Each bank's read and
    # write share a clock and a mutually exclusive address selection.
    for file, reads in {
        'tn_operand_cache.sv': ['out<=xbuf[read_index[AW-1:0]];',
                               'w_even<=weights_even[k[10:1]];',
                               'odd_data<=weights_odd[k[10:1]];'],
        'tn_route.sv':['lut_q<=lut_mem[lut_addr];']
    }.items():
        p=rtl/file
        s=p.read_text()
        for read in reads:
            assert s.count(read)==1
            if read.startswith(('w_even','odd_data')):
                # Weights are loaded one bank at a time. Stall both read ports
                # on any weight write, a stronger condition than required.
                s=s.replace(read,'if (!wfill) '+read)
            else:
                s=s.replace(read,'else '+read)
        p.write_text(s)
    runner=Path('dv/run_npu.sh').read_text()
    assert runner.count('rtl/npu/*.sv')==1
    runner=runner.replace('rtl/npu/*.sv',str(rtl)+'/*.sv').replace('work/npu-compile.log',str(base/'compile.log'))
    args=[]
    for suite in ['full','unary','dw5','pool','lut','mul','mbv3','lite0']:
        files=sorted(Path('work/p1',suite).glob('*.cmd'))
        assert files,suite
        for p in (files[:1] if suite in ('mbv3','lite0') else files):
            dst=base/suite/p.name
            dst.parent.mkdir(exist_ok=True)
            for ext in ('','.rgbx','.params','.params2','.rhs'):
                if Path(str(p)+ext).exists():
                    shutil.copyfile(str(p)+ext,str(dst)+ext)
            args.append(str(dst))
    cfg='STREAM MAC32 YOLO FUSE_SILU EARLY_WRITE ROUTE_REG POST_OVERLAP PACKED DUMP_TENSORS'
    env=dict(os.environ,TN_P1='full',**{'TN_'+flag:'1' for flag in cfg.split()})
    with (WORK/'single_port.log').open('w') as f:
        subprocess.run(['bash','-c',runner,'dv/run_npu.sh',*args],check=True,env=env,
                       stdout=f,stderr=subprocess.STDOUT)
    for path in args:
        p=Path(path)
        ref=Path('work/p1')/p.parent.name/p.name
        assert Path(path+'.tensors').read_bytes()==Path(str(ref)+'.tensors').read_bytes(),ref
    print(f'PASS {len(args)} lists: 1RW hold-on-write matches all retained 1R1W tensor dumps')

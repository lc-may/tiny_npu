"""P1 full area sensitivity. WSL: python3 evaluation/npu/area/estimate.py [--reuse]."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

os.chdir(Path(__file__).resolve().parents[3])
work=Path('work/npu_area')
work.mkdir(parents=True,exist_ok=True)
lib=work/'ng.lib'
if not lib.is_file():
    url='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib'
    lib.write_bytes(urllib.request.urlopen(url,timeout=40).read())
assert hashlib.sha256(lib.read_bytes()).hexdigest()=='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1'
yosys=os.getenv('YOSYS',str(Path.home()/'fpga-tools/oss-cad-suite/bin/yosys'))
# -nosynthesis selects the behavioral 9-bit signed multiplier in tn_mac.
# Only small register arrays are mapped to gates. Preserve seven large RAMs.
script="""read_verilog -sv -nosynthesis rtl/fpga/npu_config.sv rtl/fpga/npu32_config.sv rtl/fpga/yolo_config.sv rtl/fpga/silu_config.sv rtl/fpga/early_config.sv rtl/fpga/route_reg_config.sv rtl/fpga/post_overlap_config.sv rtl/fpga/p1_full_config.sv rtl/npu/v1/*.sv
hierarchy -check -top apb_tiny_npu
synth -top apb_tiny_npu -run coarse:fine
write_json work/npu_area/coarse.json
memory_map op_dispatch tn_post
select -assert-count 7 t:$mem_v2
opt -full
techmap
opt -fast
dfflibmap -liberty work/npu_area/ng.lib
abc -script +strash;dc2;map -liberty work/npu_area/ng.lib
clean
tee -o work/npu_area/hier.json stat -liberty work/npu_area/ng.lib -json
stat -liberty work/npu_area/ng.lib
"""
ge=[]
for name in ('hier','flat'):
    flow=script
    if name=='flat':
        flow=flow.replace('select -assert-count','flatten\nselect -assert-count')
        flow=flow.replace('coarse.json','cflat.json').replace('hier.json','flat.json')
    if '--reuse' not in sys.argv:
        ys=work/(name+'.ys')
        ys.write_text(flow)
        subprocess.run([yosys,'-Q','-l',str(work/(name+'.log')),'-s',str(ys)],check=True,stdout=subprocess.DEVNULL)
    stats=json.loads((work/(name+'.json')).read_text())['modules']
    top=stats['\\apb_tiny_npu']
    if name=='flat':
        assert top['num_cells_by_type']['$mem_v2']==7
    for module in stats.values():
        assert all(not t.startswith('$') or t in ('$mem_v2','$scopeinfo') for t in module['num_cells_by_type'])
    ge.append(top['area']/0.798)  # NAND2_X1 in this reference library
    print(name,round(ge[-1]),'GE')
coarse=json.loads((work/'coarse.json').read_text())['modules']
sizes=[]
for module in coarse.values():
    for cell in module['cells'].values():
        if cell['type']!='$mem_v2': continue
        size,width,r,w,rc,wc=(int(cell['parameters'][k],2) for k in
                              ('SIZE','WIDTH','RD_PORTS','WR_PORTS','RD_CLK_ENABLE','WR_CLK_ENABLE'))
        if size<1024: continue
        assert (width,r,w,rc,wc)==(32,1,1,1,1)
        sizes.append(size*width)
assert sorted(sizes)==[32768]*3+[65536]*4
bits=sum(sizes)
# Sensitivity only. The input areas are proxies in um^2, not UMC library data.
scenarios=[
    ('low',min(ge),0.40,0.72,0.36,0.122,0.72,0.05),
    ('mid',sum(ge)/2,0.46,0.65,0.38,0.150,0.62,0.08),
    ('high',max(ge),0.52,0.58,0.40,0.180,0.52,0.12)]
rows=[]
for mode in ['1R1W','1RW']:
    for name,g,nand,util,dp,sp,eff,margin in scenarios:
        bit=dp if mode=='1R1W' else sp
        logic=g*nand/util/1e6
        sram=bits*bit/eff/1e6
        total=(logic+sram)*(1+margin)
        rows.append(dict(ports=mode,scenario=name,GE=round(g),nand_um2=nand,util=util,bits=bits,
                         bitcell_um2=bit,macro_eff=eff,reserve=margin,logic_mm2=round(logic,5),
                         sram_mm2=round(sram,5),total_mm2=round(total,5)))
        print(mode,name,round(logic,4),round(sram,4),round(total,4))
reports = Path('evaluation/npu/reports')
reports.mkdir(parents=True, exist_ok=True)
with (reports/'npu_p1_umc22_area.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)

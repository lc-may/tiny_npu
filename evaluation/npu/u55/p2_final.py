"""Combine the validated suite plans for a single SRAM programming session.

Weight packets shared by all images of a model are uploaded once at the
start of its group. The next group can replace them after all its runs.
"""
import csv
import json
import shutil

from audit import REPORTS, save
from p1_cases import packet
from p1_models import ROOT
from step05_report import ROOT as P0

SUITES=['full','p2_reuse','p2_softmax','native','unary','p2_real_reuse',
        'p2_tiles_reuse','p2_tiles_dw','mbv3','p2_lite0_softmax']
DEST=ROOT/'p2_final'


def refs(suite):
    if suite=='native':
        file='npu_step05_rtl.csv'
    elif suite in ('full','unary','mbv3'):
        file='npu_p1_'+suite+'_rtl.csv'
    else:
        file='npu_'+suite+'_rtl.csv'
    with (REPORTS/file).open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    if suite=='native':
        rows=[r for r in rows if r['mode']=='native']
    return {r.get('sample',r.get('probe',r.get('case',r.get('name')))):r for r in rows}


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    cases,reference=[],[]
    for suite in SUITES:
        folder=P0 if suite=='native' else ROOT/suite
        plan=json.loads((folder/('native.json' if suite=='native' else 'plan.json')).read_text())
        rows=refs(suite)
        assert set(rows)=={c['name'] for c in plan['cases']}
        def stage(part):
            name=suite+'__'+part['file'].replace('/','__').replace('\\','__')
            shutil.copyfile(folder/part['file'],DEST/name)
            info=packet(DEST,name,part['offset'])
            assert info['crc']==part['crc'] and info['length']==part['length']
            return info
        for i,c in enumerate(plan['cases']):
            name=suite+'__'+c['name']
            model=plan if suite=='native' else c
            test=dict(name=name,suite=suite,sample=c['name'],count=model['count'],
                      heads=model['heads'],cmd=stage(model['cmd']),image=stage(c['image']))
            for key in ('params','params2'):
                part=c.get(key) or (plan.get(key) if i==0 else None)
                if part:
                    test[key]=stage(part)
            if c.get('rhs'):
                test['rhs']=stage(c['rhs'])
            if c.get('tile'):
                test['tile']=c['tile']
            shutil.copyfile(folder/(c['name']+'.gold'),DEST/(name+'.gold'))
            ref=rows[c['name']]
            reference.append(dict(probe=name,suite=suite,sample=c['name'],
                                  commands=ref['commands'],reads=ref['reads'],writes=ref['writes']))
            cases.append(test)
    (DEST/'plan.json').write_text(json.dumps(dict(cases=cases),indent=2)+'\n')
    save('npu_p2_final_rtl.csv',reference)
    print('Prepared',len(cases),'cases, 1 SRAM load,',len(SUITES),'groups')


if __name__=='__main__':
    main()

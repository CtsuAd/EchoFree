"""Validation and locked evaluation. Run from the repository root."""
import json
from pathlib import Path
import argparse
import numpy as np
from . import FS
from .corpus import CFG,GUIDS,write_csv,ms_pair
from .fetch import checksum
from .dsp import process
from .metrics import power,db,record,summarize
from .mix import make
from .model import load

CORE=['dsp.py','features.py','model.py','metrics.py','mix.py','rooms.py','evaluate.py','corpus.py']
def signatures(weights):
    paths=['echofree/'+k for k in CORE]+['configs/'+k for k in ['study.json','test.json','val.json','sources.csv','rooms.csv','external.csv']]
    return {k:checksum(k) for k in paths+[str(Path(weights).as_posix())]}

def predict(x,d,m,net):
    if m=='unprotected': return process(x,d,'mdf',protect=False)
    return process(x,d,m,net)

def devices(methods,net,out):
    rows=[]
    for i,g in enumerate(GUIDS):
        for case in ['farend_singletalk','farend_singletalk_with_movement','doubletalk']:
            x,d=ms_pair(g,case)
            for m in methods:
                y=predict(x,d,m,net)
                assert np.isfinite(y).all()
                rows.append(dict(group=i,case='device_'+case,method=m,n=len(y),
                                 output_db=db(power(y),power(d)),peak=float(abs(y).max())))
    write_csv(out/'devices.csv',rows)
    return rows

def run(split,weights,out,cache=True):
    import torch
    torch.set_num_threads(1)
    if split=='test':
        lock=json.loads(Path('configs/frozen.json').read_text())
        if signatures(weights)!=lock['files']: raise ValueError('Method, protocol or weights changed')
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    net=load(weights)
    methods=['mic','half','mute','nlms','unprotected','mdf','hybrid'] if split=='test' else ['mic','mdf','hybrid']
    rows=[]
    curves=[]
    for j,r in enumerate(json.loads(Path('configs/'+split+'.json').read_text())):
        assert r['split']==split
        case=r['case']
        group=r['group']
        x,d,s,e=make(r)
        audio=dict(far=x,near=s,echo=e)
        for m in methods:
            y=predict(x,d,m,net)
            assert len(y)==len(d) and np.isfinite(y).all()
            audio[m]=y
            key=dict(group=group,case=case,method=m)
            scores,curve=record(case,d,y,s,e)
            rows.append({**key,**scores,'peak':float(abs(y).max())})
            curves.extend([{**key,**w} for w in curve])
        if cache:
            folder=Path('work')/('audit_'+split)
            folder.mkdir(exist_ok=True,parents=True)
            np.savez(folder/f'{group:02d}_{case}.npz',**audio)
        if j%4==3: print(split,j+1,flush=True)
    write_csv(out/'trials.csv',rows)
    write_csv(out/'windows.csv',curves)
    if split=='test':
        rows+=devices(methods,net,out)
    summary=summarize(rows)
    write_csv(out/'summary.csv',summary)
    for r in summary:
        if r['method']=='hybrid' and r['reference']=='absolute' and r['metric'] in (
                'steady_db','erle_db','si_improvement_db','voice_db','error_improvement_db','recovery_s'):
            print(r['case'],r['metric'],round(r['mean'],3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    p.add_argument('weights')
    p.add_argument('out')
    args=p.parse_args()
    run(args.split,args.weights,args.out,cache=args.split=='test')

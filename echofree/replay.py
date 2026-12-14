"""Offline smoke run or full paired rerun without replacing published CSVs."""
import json
import argparse
import os
from pathlib import Path
from .fetch import checksum,DATA
from .corpus import read_csv
from .infer import infer
from .freeze import WEIGHTS
from .evaluate import run,signatures

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    lock=json.loads(Path('configs/frozen.json').read_text())
    assert signatures(WEIGHTS)==lock['files']
    if a.full:
        for file,base,column in [('sources',DATA,'path'),('rooms',DATA/'air','name'),('external',DATA/'microsoft','path')]:
            for row in read_csv('configs/'+file+'.csv'):
                if file=='sources' and row['split']!='test':continue
                path=base/row[column]
                if not path.exists() or checksum(path)!=row['sha256']:raise ValueError(f'Check data source {path}')
        out=Path('work/reproduction')
        run('test',WEIGHTS,out)
        from qa.verify import check_trials
        audit=check_trials(out)
        print(audit)
        for name in ('trials','windows','summary','devices'):
            rows=read_csv(out/(name+'.csv'))
            ref=read_csv('results/test/'+name+'.csv')
            assert len(rows)==len(ref)
            maximum=0.
            for x,y in zip(rows,ref):
                for k,v in x.items():
                    if v==y[k]:continue
                    maximum=max(maximum,abs(float(v)-float(y[k])))
            print(name,'largest absolute reproduction difference',maximum)
            if maximum>1.e-3: raise ValueError('Numerical discrepancy in '+name)
        from .benchmark import measure
        from .model import load
        from .corpus import write_csv
        write_csv(out/'benchmark.csv',measure(load(WEIGHTS),300))
        print('Full study verified in',out)
    else:
        import soundfile as sf
        import numpy as np
        from .metrics import scores
        folder=Path('site/audio/conversation')
        d,s=[sf.read(folder/(k+'.wav'))[0] for k in ('mic','near')]
        t=slice(round(7.2*16000),round(12.45*16000))
        # The input pair here is quantized like the downloaded WAVs.
        for key in ['mic','nlms','mdf','hybrid']:
            out=Path('work/quick')/(key+'.wav')
            infer(folder/'far.wav',folder/'mic.wav',out,key,block=701)
            y=sf.read(out)[0]
            assert len(y)==len(s) and np.isfinite(y).all()
            print('Double talk, improvement in dB',round(scores(d[t],y[t],s[t])['error_improvement_db'],3))
        print('Replayed the distributed PCM inputs. Full evaluation uses float mixtures.')
if __name__=='__main__': main()

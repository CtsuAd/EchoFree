"""Resumable feature extraction. No test mode in this entry point."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .features import training_data
from .mix import recipe,make
from .corpus import CFG
from .fetch import checksum

CACHE=Path('work/features')
def batch(job):
    split,start,stop=job
    dest=CACHE/split/f'{start:05d}.npy'
    if not dest.exists():
        items=[]
        for i in range(start,stop):
            r=recipe(split,i)
            x,d,s,_=make(r)
            items.append(training_data(x,d,s))
        data=np.stack(items)
        if not np.isfinite(data).all(): raise ValueError(dest)
        temp=dest.with_suffix('.partial')
        with temp.open('wb') as f:
            np.save(f,data)
        temp.replace(dest)
    return str(dest)

def prepare(workers):
    CACHE.mkdir(parents=True,exist_ok=True)
    version={p:checksum(p) for p in ('configs/study.json','configs/sources.csv','echofree/dsp.py',
                                 'echofree/mix.py','echofree/features.py','echofree/rooms.py')}
    marker=CACHE/'fingerprint.json'
    if marker.exists() and version!=json.loads(marker.read_text()):
        raise ValueError('Source/config changed. Use a fresh work/features folder.')
    marker.write_text(json.dumps(version,indent=2))
    jobs=[]
    for split in ['val','train']:
        folder=CACHE/split
        folder.mkdir(exist_ok=True)
        count=CFG[split+'_examples']
        (folder/'recipes.jsonl').write_text(''.join(json.dumps(recipe(split,i))+'\n' for i in range(count)))
        jobs.extend((split,i,min(i+16,count)) for i in range(0,count,16))
    with ProcessPoolExecutor(workers) as pool:
        for j,f in enumerate(pool.map(batch,jobs)):
            print(j+1,'/',len(jobs),f,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    prepare(parser.parse_args().workers)

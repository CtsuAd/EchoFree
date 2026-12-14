"""Single-stream file throughput with observed per-hop timings, no audio devices."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from .dsp import Stream
from .model import load
from .corpus import write_csv
from .demo import SCENES,mix
from . import HOP,FS

def measure(model,seconds=70):
    torch.set_num_threads(1)
    proc=psutil.Process()
    x,d,*_=mix(SCENES[0])
    pairs=list(zip(x.reshape(-1,HOP),d.reshape(-1,HOP)))
    summary=[]
    for m in ('mic','nlms','mdf','hybrid'):
        engine=Stream(m,model)
        for a,b in pairs[:150]: engine.push(a,b)
        engine.reset()
        base=peak=proc.memory_info().rss
        elapsed=[]
        total=0
        high=0.
        for i in range(round(seconds*FS/HOP)):
            a,b=pairs[i%len(pairs)]
            start=time.perf_counter_ns()
            y=engine.push(a,b)
            elapsed.append((time.perf_counter_ns()-start)*1e-6)
            total+=len(y)
            if len(y): high=max(high,float(np.max(abs(y))))
            assert np.isfinite(y).all()
            if i%100==0: peak=max(peak,proc.memory_info().rss)
        start=time.perf_counter_ns()
        last=engine.finish()
        flush=(time.perf_counter_ns()-start)*1e-6
        total+=len(last)
        assert total==len(elapsed)*HOP and np.isfinite(last).all()
        a=np.array(elapsed)
        row=dict(method=m,blocks=len(a),buffer_ms=10,overlap_ms=10 if m=='hybrid' else 0,
                 mean_ms=a.mean(),p50_ms=np.median(a),p95_ms=np.percentile(a,95),p99_ms=np.percentile(a,99),
                 max_ms=a.max(),flush_ms=flush,late_blocks=int((a>10).sum()),late_pct=(a>10).mean()*100,
                 rtf=(a.sum()+flush)/(total/FS*1000),peak_rss_mib=peak/2**20,rss_growth_mib=(peak-base)/2**20,peak=high)
        print(row,flush=True)
        summary.append(row)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights')
    p.add_argument('--seconds',type=int,default=70)
    p.add_argument('--out',default='results/benchmark.csv')
    a=p.parse_args()
    write_csv(a.out,measure(load(a.weights),a.seconds))

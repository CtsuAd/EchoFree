"""Check short near-voice drops in validation. Uses targets only for scoring."""
import argparse
import json
import numpy as np
import torch
from pathlib import Path
from .features import INDEX,WIN,frontend,encode
from .model import load
from .mix import make,rms
from .corpus import write_csv
from . import FS,HOP

def inspect(models):
    torch.set_num_threads(1)
    nets={m:load('runs/'+m+'/best.pt') for m in models}
    rows=[]
    with torch.inference_mode():
        for r in json.loads(Path('configs/val.json').read_text()):
            if r['case'] not in ('double-6','double0','double+6','hall'): continue
            x,d,s,e=make(r)
            spectra=frontend(x,d)
            features=torch.from_numpy(encode(spectra))[None]
            # Determine exact activity gate from this frame's new half-block.
            level=np.fft.irfft(spectra[:,0])[:,HOP:]/WIN[HOP:]
            bypass=np.convolve((np.sum(level**2,1)>1e-7).astype(float),np.ones(30))[:len(level)]==0
            outputs={}
            for name,net in nets.items():
                mask=net(features)[0][0].numpy()[:,INDEX]
                mask[bypass]=1.
                z=np.fft.irfft(spectra[:,2]*mask)*WIN
                outputs[name]=(z[:-1,HOP:]+z[1:,:HOP]).reshape(-1)
            for i in range(2*FS,len(x),FS//4):
                t=slice(i,i+FS//4)
                if rms(s[t])<.15*rms(s) or rms(e[t])<.15*rms(e): continue
                for name,y in outputs.items():
                    A=np.stack([s[t],e[t],np.ones(len(s[t]))],axis=1)
                    alpha=np.linalg.lstsq(A,y[t],rcond=None)[0][0]
                    rows.append(dict(group=r['group'],case=r['case'],start=i/FS,model=name,
                                    gain_db=20*np.log10(max(abs(alpha),1e-7))))
    for name in models:
        v=np.array([r['gain_db'] for r in rows if r['model']==name])
        print(name,len(v),'p05, median, min',np.round(np.percentile(v,[5,50,0]),3),'below -6 dB',sum(v< -6))
    write_csv('results/validation_words.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    inspect(p.parse_args().models)

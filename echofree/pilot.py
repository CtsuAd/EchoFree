"""Validation only. Compare the same speech and room for each variant."""
import json
from pathlib import Path
import numpy as np
from .mix import make, rms
from .dsp import process
from .corpus import write_csv
from . import FS

def pilot():
    rows=[]
    for r in json.loads(Path('configs/val.json').read_text()):
        assert r['split']=='val'
        x,d,s,e=make(r)
        for name in ['uniform','weighted','warm','mdf','open','nlms']:
            y=process(x,d,'mdf' if name=='open' else name,protect=name!='open')
            def gain(a,b):
                t=slice(a*FS,b*FS)
                return float(20*np.log10(rms(d[t]-s[t])/rms(y[t]-s[t])))
            rows.append(dict(group=r['group'],case=r['case'],variant=name,all_db=gain(0,10),
                             first_db=gain(0,2),dt_db=gain(2,10),post_db=gain(5,6),end_db=gain(8,10)))
    write_csv('results/dsp_pilot.csv',rows)
    for k in ['far','near','double-6','double0','double+6','change','hall']:
        for name in ['uniform','weighted','warm','mdf','open','nlms']:
            take=[r for r in rows if r['case']==k and r['variant']==name]
            print(k,name,np.round(np.mean([[r[f] for f in ['all_db','first_db','dt_db','post_db','end_db']] for r in take],0),2))
if __name__=='__main__': pilot()

import json
import subprocess
import numpy as np
from echofree.dsp import nlms

def test_web_worker():
    rng=np.random.default_rng(91)
    x=rng.normal(0,.04,3500).astype('f')
    d=rng.normal(0,.05,len(x)).astype('f')
    js="""const {cancel}=require('./site/worker.js');
    const [x,d]=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(Array.from(cancel(x,d,.28))));"""
    result=subprocess.run(['node','-e',js],input=json.dumps([x.tolist(),d.tolist()]),
                          capture_output=True,text=True,check=True)
    ref=nlms(x.astype(float),d.astype(float),np.zeros(1024),np.zeros(1024),.28)
    err=max(abs(np.array(json.loads(result.stdout))-ref))
    print('JS vs Python max abs',err)
    assert err<1.e-7

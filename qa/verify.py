"""Independent audit of saved predictions. Does not import the EchoFree package."""
import csv
import json
import hashlib
import math
import wave
from pathlib import Path
import numpy as np
from scipy.signal import correlate

def table(path):
    with open(path,newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def level(x):
    return np.sqrt(np.sum(x**2)/x.size)

def scale(y,s):
    # Linear least squares with an intercept, independent of the projection code.
    A=np.stack([s,np.ones_like(s)],axis=1)
    a,b=np.linalg.lstsq(A,y,rcond=None)[0]
    residual=y-(s*a+b)
    return 20*np.log10(abs(a)*np.std(s)/level(residual)),20*np.log10(abs(a))

def check_trials(root='results/test',cache='work/audit_test'):
    rows=table(Path(root)/'trials.csv')
    assert len(rows)==20*8*7
    byid={(int(r['group']),r['case'],r['method']):r for r in rows}
    assert len(rows)==len(byid)
    err=[]
    n=0
    for path in sorted(Path(cache).glob('*.npz')):
        g,case=path.stem.split('_')
        with np.load(path) as z:
            d=z['mic'];s=z['near']
            assert np.all(z['mute']==0) and np.all(z['half']==d/2)
            t=0 if case in ('near','far') else (80000 if case=='change' else 32000)
            assert len(d)==160000 and np.all(np.isfinite(d))
            single=case in ('far','change')
            if not single: baseline=scale(d[t:],s[t:])[0]
            echo=z['echo']
            for m in ['mic','half','mute','nlms','mdf','unprotected','hybrid']:
                r=byid[int(g),case,m]
                y=z[m]
                n+=1
                if m=='mute':
                    assert not r['si_improvement_db'] and not r['erle_db']
                    continue
                if single:
                    expected=20*np.log10(level(d[t:])/level(y[t:]))
                    err.append(abs(float(r['erle_db'])-expected))
                    run,sec,hit=0,5.,0
                    for i in range(t,t+80000,4000):
                        sl=slice(i,i+4000)
                        ok=level(echo[sl])**2>max(1e-8,10*level(d[sl]-echo[sl])**2)
                        run=run+1 if ok and level(d[sl])>=math.sqrt(10)*level(y[sl]) else 0
                        if run==2:
                            sec=(i+4000-t)/16000;hit=1
                            break
                    assert float(r['recovery_s'])==sec and int(r['success'])==hit
                else:
                    si,gain=scale(y[t:],s[t:])
                    err.extend([abs(float(r['si_improvement_db'])-si+baseline),abs(float(r['voice_db'])-gain)])
                    delta=20*np.log10(level((d-s)[t:])/level((y-s)[t:]))
                    err.append(abs(float(r['error_improvement_db'])-delta))
                    if case=='near': assert np.max(abs(y-d))<1e-12 or m=='half'
    assert n==len(rows) and max(err)<1e-8
    summary=table(Path(root)/'summary.csv')
    for r in summary:
        if r['method']=='hybrid' and r['reference']=='mdf' and r['metric'] in ('erle_db','si_improvement_db','voice_db'):
            paired=[float(byid[i,r['case'],'hybrid'][r['metric']])-float(byid[i,r['case'],'mdf'][r['metric']]) for i in range(20)]
            assert abs(sum(paired)/20-float(r['mean']))<1e-10
            rng=np.random.default_rng(27182)
            draws=np.array(paired)[rng.integers(0,20,(10000,20))]
            np.testing.assert_allclose(np.quantile(draws.mean(axis=1),[.025,.975]),[float(r['lo95']),float(r['hi95'])],atol=1e-9)
    curves=table(Path(root)/'windows.csv')
    for g in range(20):
        for case in ['far','change']:
            with np.load(Path(cache)/f'{g:02d}_{case}.npz') as z:
                signals=dict(z)
                for r in curves:
                    if int(r['group'])!=g or r['case']!=case or not r['erle_db']:continue
                    j=round(float(r['end_s'])*16000)
                    d=signals['mic'][j-4000:j]
                    y=signals[r['method']][j-4000:j]
                    assert abs(20*math.log10(level(d)/level(y))-float(r['erle_db']))<1e-8
    return dict(predictions=n,values=len(err),max_abs_db=float(max(err)),windows=len(curves))

def read(p):
    with wave.open(str(p),'rb') as f:
        assert f.getsampwidth()==2 and f.getframerate()==16000 and f.getnchannels()==1
        return np.frombuffer(f.readframes(f.getnframes()),'<i2')/32768.

def demo_check():
    data=[]
    for folder in sorted(Path('site/audio').iterdir()):
        cfg=json.loads((folder/'source.json').read_text())
        tracks={}
        for key,sha in cfg['tracks'].items():
            p=folder/(key+'.wav')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
            tracks[key]=read(p)
            assert len(tracks[key])==cfg['samples'] and abs(tracks[key]).max()<.999
        s=tracks['near']
        assert len(tracks)==6
        for key,y in tracks.items():
            if key=='far': continue
            lag=int(abs(correlate(y,s)).argmax())-len(s)+1
            # Filtering can slightly move the broad speech correlation maximum.
            # Verify metadata and independent impulse alignment in addition.
            assert abs(lag)<=1,(folder,key,lag)
            for (a,label),(b,_) in zip(cfg['regions'],cfg['regions'][1:]+[[cfg['duration'],'']]):
                sl=slice(round(a*16000),round(b*16000))
                z=y[sl];q=s[sl]
                data.append(dict(scene=cfg['id'],track=key,section=label,start=a,end=b,
                                 residual_dbfs=20*np.log10(max(level(z-q),1.e-10)),
                                 voice_db=scale(z,q)[1] if level(q)>.001 else '',near_lag=lag))
    with open('results/demo.csv','w',newline='') as f:
        w=csv.DictWriter(f,data[0].keys());w.writeheader();w.writerows(data)
    return len(data)

if __name__=='__main__':
    info=check_trials()
    info['demo_segments']=demo_check()
    Path('results/audit.json').write_text(json.dumps(info,indent=2))
    print(info)

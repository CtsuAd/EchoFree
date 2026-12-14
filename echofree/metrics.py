"""Paired, scale-aware metrics. Each independent group contributes once."""
import numpy as np
from .corpus import CFG
from . import FS

def power(x):
    return float(np.mean(np.square(x)))

def db(a,b):
    if a<=1.e-16 or b<=1.e-16: return None
    return float(10*np.log10(a/b))

def delta(a,b):
    return a-b if a is not None and b is not None else None

def speech(y,s):
    s=s-s.mean()
    y=y-y.mean()
    if power(s)<1.e-10 or power(y)<1.e-14: return None,None
    alpha=float(np.mean(y*s)/power(s))
    return db(alpha**2*power(s),power(y-alpha*s)),db(alpha**2,1.)

def scores(d,y,s):
    out=dict(output_db=db(power(y),power(d)))
    if power(s)<1.e-10: return out
    si,projection=speech(y,s)
    out.update(si_db=si,si_improvement_db=delta(si,speech(d,s)[0]),
               level_db=db(power(y),power(s)),voice_db=projection,
               error_improvement_db=db(power(d-s),power(y-s)),
               relative_error_db=db(power(y-s),power(s)))
    return out

def echo_windows(d,y,e):
    step=FS*CFG['recovery_window_ms']//1000
    items=[]
    for i in range(0,len(d)-step+1,step):
        t=slice(i,i+step)
        usable=power(e[t])>max(1.e-8,10*power(d[t]-e[t]))
        items.append(dict(end_s=(i+step)/FS,active=int(usable),
                          mic_db=db(power(d[t]),1.),output_dbfs=db(power(y[t]),1.),
                          erle_db=db(power(d[t]),power(y[t])) if usable else None))
    return items

def recovery(windows,start):
    streak=0
    for w in windows:
        if not start<w['end_s']<=start+5: continue
        if w['erle_db'] is not None and w['erle_db']>=CFG['recovery_db']:
            streak+=1
            if streak>=CFG['recovery_consecutive']: return w['end_s']-start,1
        else: streak=0
    return 5.,0

def record(case,d,y,s,e):
    rows=[]
    if case in ['far','change']:
        rows=echo_windows(d,y,e)
        t0=0 if case=='far' else 5
        sec,success=recovery(rows,t0)
        out=dict(recovery_s=sec,success=success)
        for key,start,end in [('erle_db',t0,10),('steady_db',8,10),('before_db',3,5),('first_db',t0,t0+1)]:
            sl=slice(start*FS,end*FS)
            out[key]=db(power(d[sl]),power(y[sl])) if power(e[sl])>10*power(d[sl]-e[sl]) else None
        if case=='far':
            active=[w['erle_db'] for w in rows if w['end_s']>5 and w['erle_db'] is not None]
            out['window_sd_db']=float(np.std(active)) if active else None
        return out,rows
    t=slice(None) if case=='near' else slice(FS*2,None)
    return scores(d[t],y[t],s[t]),rows

def summarize(rows):
    results=[]
    measures=['erle_db','first_db','steady_db','before_db','window_sd_db','recovery_s','success',
              'si_improvement_db','voice_db','level_db','error_improvement_db','relative_error_db','output_db']
    for case in sorted({r['case'] for r in rows}):
        pool=[r for r in rows if r['case']==case]
        for metric in measures:
            by={}
            for r in pool:
                v=r.get(metric)
                if v is not None and np.isfinite(v):
                    g=by.setdefault(r['method'],{})
                    assert r['group'] not in g
                    g[r['group']]=v
            for method,group in by.items():
                for ref in [None,'mdf']:
                    if ref and (ref not in by or method==ref): continue
                    values=np.array([group[k]-(by[ref][k] if ref else 0) for k in sorted(group) if not ref or k in by[ref]],float)
                    n=len(values)
                    if not n: continue
                    rng=np.random.default_rng(CFG['bootstrap_seed'])
                    sample=rng.choice(values,(CFG['paired_draws'],n),replace=True).mean(1)
                    low,high=np.percentile(sample,[2.5,97.5])
                    results.append(dict(case=case,method=method,reference=ref or 'absolute',metric=metric,n=n,
                                        mean=values.mean(),median=np.median(values),sd=values.std(ddof=1) if n>1 else None,
                                        lo95=low if n>1 else None,hi95=high if n>1 else None))
    return results

"""Deterministic two-source mixtures. No targets or recipe fields enter a processor."""
import json
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter
from . import FS
from .corpus import DATA, read_csv, CFG, INDEX
from .rooms import room

def rms(x):
    return np.sqrt(np.mean(x*x)+1e-16)

@lru_cache(maxsize=4)
def library(split):
    by_speaker={}
    for row in read_csv(INDEX):
        if row['split']==split:
            by_speaker.setdefault(row['speaker'],[]).append(row)
    return by_speaker

def draw(rows,n,rng):
    """A recipe references exact [start, end) sample intervals in source files."""
    parts=[]
    for j in rng.permutation(len(rows)):
        r=rows[j]
        take=min(int(r['n']),n)
        start=int(rng.integers(int(r['n'])-take+1))
        parts.append([r['path'],start,start+take])
        n-=take
        if n==0: return parts
    raise ValueError('Not enough speech')

def recipe(split,i,case=None):
    base=CFG['seed'][split]
    lib=library(split)
    n=FS*CFG['eval_seconds' if case else 'train_seconds']
    rng=np.random.default_rng(base+i)
    if case:
        perm=np.random.default_rng(base).permutation(sorted(lib))
        f,s=perm[2*i:2*i+2]
        idx=(CFG['cases']+CFG['test_extra']).index(case)
        acoustic_seed=base+10000+100*i+(2 if case.startswith('double') else idx)
    else:
        f,s=rng.choice(sorted(lib),2,replace=False)
        acoustic_seed=base+10000+i
    far,near=draw(lib[f],n,rng),draw(lib[s],n,rng)
    rng=np.random.default_rng(acoustic_seed)
    if case is None:
        case=str(rng.choice(['near','far','double','overlap','interleave','switch','change'],
                            p=[.055,.16,.255,.16,.16,.13,.08]))
    ser=float(rng.uniform(-10,12))
    if case.startswith('double') and case!='double': ser=float(case[6:])
    if case in ('hall','measured'): ser=0.
    rt=float(rng.uniform(.15,.65))
    delay=int(rng.integers(250,3380))
    new=int(rng.integers(240,3620))
    if abs(new-delay)<780:
        new=delay+1050 if delay<2500 else delay-1050
    change=n//2 if case in ('switch','change') else None
    air=None
    if case=='measured':
        air=read_csv('configs/rooms.csv')[i]['name']
    refl=float(rng.uniform(.28,.84))
    if case=='hall' or (n==6*FS and rng.random()<.12):
        rt=float(rng.uniform(.74,1.12))
        refl=float(rng.uniform(1.,1.6))
    return dict(split=split,group=i,case=case,speakers=[str(f),str(s)],far=far,near=near,
                seed=acoustic_seed,room_seed=acoustic_seed*2,rt=rt,reflections=refl,measured=air,
                delay=delay,new_delay=new,switch=change,ser=ser,drive=float(rng.uniform(0.3,5.)),
                clock_ppm=float(rng.choice([0,0,0,0,rng.uniform(-14,14)])),
                noise_db=float(rng.uniform(-54,-38)),level=float(rng.uniform(.030,.062)),n=n)

def recipes(split):
    for i in range(CFG[split+'_pairs']):
        for case in CFG['cases']+(CFG['test_extra'] if split=='test' else []):
            yield recipe(split,i,case)

def signal(parts):
    chunks=[]
    for p,i,j in parts:
        a,fs=sf.read(DATA/p,start=i,stop=j)
        assert fs==FS and len(a)==j-i
        a-=a.mean()
        w=np.linspace(0,1,min(128,len(a)//2))
        if len(w):
            a[:len(w)]*=w
            a[-len(w):]*=w[::-1]
        chunks.append(a)
    return np.concatenate(chunks)

def make(r):
    n=r['n']
    rng=np.random.default_rng(r['seed']+90000000)
    x,s=signal(r['far']),signal(r['near'])
    case=r['case']
    if case=='near': x*=0
    if case in ('far','change'): s*=0
    if case.startswith('double') or case in ('hall','measured'):
        k=2*FS if r['split']=='test' or n==10*FS else int(rng.uniform(.45,2.4)*FS)
        s[:k]=0
        s[k:k+160]*=np.linspace(0,1,160)
    if case=='interleave':
        x[2*FS:4*FS]=0
        s[:2*FS]=0
    if case=='switch':
        s[:FS]=0
        s[4*FS:]=0
    x*=r['level']/rms(x)
    t=np.arange(n)
    v=np.interp(t*(1+r['clock_ppm']*1e-6),t,x)
    v=np.tanh(r['drive']*v)/r['drive']
    def echo(seed,delay):
        if r['measured']:
            h=sf.read(DATA/'air'/r['measured'])[0][:FS*2,0]
            h=h[max(0,np.argmax(abs(h))-64):]
        else:
            h=room(seed,r['rt'],r['reflections'])
        return fftconvolve(v,np.pad(h,(delay,0)))[:n]
    e=echo(r['room_seed'],r['delay'])
    if r['switch']:
        ramp=np.clip((t-r['switch'])/64,0,1)
        e=e*(1-ramp)+echo(r['room_seed']+1,r['new_delay'])*ramp
    e*=r['level']*rng.uniform(.55,1.15)/rms(e)
    region=slice(2*FS,n) if n==10*FS else slice(None)
    target=rms(e[region])*10**(r['ser']/20) if case!='near' else r['level']
    s*=target/rms(s[region])
    noise=lfilter([1],[1,-rng.uniform(0,.92)],rng.normal(size=n))
    noise*=r['level']*10**(r['noise_db']/20)/rms(noise)
    d=s+e+noise
    scale=min(1.,.92/max(abs(a).max() for a in [x,d,s,e]))
    return [a*scale for a in [x,d,s,e]]

def seal():
    for split in ('val','test'):
        items=list(recipes(split))
        path=Path(f'configs/{split}.json')
        raw=json.dumps(items,sort_keys=True,indent=1).encode()+b'\n'
        if path.exists() and path.read_bytes()!=raw: raise RuntimeError('Split changed')
        path.write_bytes(raw)
        print(split,len(items),hashlib.sha256(raw).hexdigest())

if __name__=='__main__': seal()

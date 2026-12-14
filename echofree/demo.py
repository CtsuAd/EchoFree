"""Public listening material. Source mixing is isolated from inference."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from . import FS
from .fetch import DATA, checksum
from .rooms import room
from .dsp import process

J='1272-135031-'
E='1462-170142-'
T='1462-170145-'
A='1462-170138-'
R='1272-141231-'
SCENES=[
    dict(id='conversation',title='Double talk',duration=18.8,
         far=[(0,J+'0004'),(7.2,J+'0006'),(11.5,J+'0003'),(16.4,J+'0012')],
         near=[(4.5,E+'0007'),(7.25,E+'0008'),(14.95,T+'0006')],
         rt=.26,delay=86,gain=.88,change=12.45,new=142,drive=1.4,seed=91400,
         regions=[(0,'Far only'),(4.5,'Near only'),(7.2,'Double talk'),(12.45,'Path shift'),(14.95,'Recovery')]),
    dict(id='hall',title='Long reverb',duration=17.6,
         far=[(0,A+'0001'),(4.15,A+'0009'),(6.95,A+'0016'),(10.65,A+'0007'),(16,T+'0018')],
         near=[(4.3,J+'0008'),(8.1,J+'0009'),(13.3,J+'0019')],
         rt=.93,delay=54,gain=1.05,drive=2.1,seed=91401,
         regions=[(0,'Far only'),(4.3,'Double talk'),(10.3,'Far only'),(13.3,'Double talk')]),
    dict(id='move',title='Path change',duration=18.4,
         far=[(0,R+'0004'),(5.2,R+'0005'),(11.2,R+'0016'),(13.18,R+'0020')],
         near=[(2.5,T+'0009'),(5.6,T+'0014'),(13.45,E+'0039')],
         rt=.38,delay=58,gain=1.,change=9.1,new=206,drive=.65,seed=91402,
         regions=[(0,'Far only'),(2.5,'Double talk'),(9.1,'Path shift'),(11.1,'Recovery'),(13.45,'Double talk')]),
    dict(id='soft',title='Quiet voice',duration=15.4,
         far=[(0,R+'0015'),(5.9,R+'0007'),(10.85,R+'0024')],
         near=[(.2,E+'0003'),(3.2,T+'0005'),(7.1,E+'0011'),(11.3,E+'0030')],
         rt=.32,delay=123,gain=2.8,drive=1.45,seed=91403,
         regions=[(0,'Cold start'),(3.2,'Double talk'),(7.1,'Quiet near'),(11.3,'Double talk')])
]
# Each take occupies its full natural length, including the reader's pauses.
SCENES[1]['duration']=18.4

def source(takes,n):
    s=np.zeros(n)
    for sec,k in takes:
        speaker,chapter,_=k.split('-')
        p=DATA/'LibriSpeech'/'dev-clean'/speaker/chapter/(k+'.flac')
        a,fs=sf.read(p)
        assert fs==FS
        a-=a.mean()
        w=np.linspace(0,1,240)
        a[:240]*=w
        a[-240:]*=w[::-1]
        i=round(sec*FS)
        assert i+len(a)<=n and not np.any(s[i:i+len(a)])
        s[i:i+len(a)]=a*.061/rms(a)
    return s

def rms(a):
    return np.sqrt(np.mean(a*a)+1.e-16)

def mix(cfg):
    n=round(cfg['duration']*FS)
    x=source(cfg['far'],n)
    s=source(cfg['near'],n)
    rng=np.random.default_rng(cfg['seed'])
    v=np.tanh(cfg['drive']*x)/cfg['drive']
    def path(ms,seed):
        h=room(seed,cfg['rt'],1.5 if cfg['id']=='hall' else .52)
        a=fftconvolve(v,np.pad(h,(ms*16,0)))[:n]
        return a*rms(x)/rms(a)
    echo=path(cfg['delay'],cfg['seed'])
    if 'change' in cfg:
        alpha=np.clip((np.arange(n)/FS-cfg['change'])*200,0,1)
        echo=echo*(1-alpha)+path(cfg['new'],cfg['seed']+10)*alpha
    echo*=cfg['gain']
    mic=s+echo+rng.normal(0,.00045,n)
    k=min(1,.78/max(abs(mic).max(),abs(s).max(),abs(x).max()))
    return [y*k for y in (x,mic,s,echo)]

def render(cfg,root,model=None):
    out=Path(root)/cfg['id']
    out.mkdir(parents=True,exist_ok=True)
    x,d,s,true_echo=mix(cfg)
    tracks=dict(mic=d,nlms=process(x,d,'nlms'),mdf=process(x,d),near=s,far=x)
    if model: tracks['hybrid']=process(x,d,'hybrid',model)
    gain=min(1.,.92/max(np.abs(a).max() for a in tracks.values()))
    info={**cfg,'scale':gain,'samples':len(x),'tracks':{}}
    for k,y in tracks.items():
        path=out/(k+'.wav')
        assert len(y)==len(x) and np.isfinite(y).all()
        sf.write(path,y*gain,FS,subtype='PCM_16')
        info['tracks'][k]=checksum(path)
    for (i,label),(j,_) in zip(cfg['regions'],cfg['regions'][1:]+[(cfg['duration'],'')]):
        t=slice(round(i*FS),round(j*FS))
        print(label,'error dBFS', {k:round(float(20*np.log10(rms((a-s)[t]))),2) for k,a in tracks.items() if k not in ('near','far')})
    (out/'source.json').write_text(json.dumps(info,indent=2)+'\n')
    return info

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        from .model import load
        net=load(sys.argv[1])
        for c in SCENES: render(c,'site/audio',net)
    else:
        for c in SCENES: render(c,'work/first')

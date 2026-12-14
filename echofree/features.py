"""Identical single-frame and vectorized features, including causal smoothing."""
import numpy as np
from scipy.signal import lfilter
from . import HOP
from .dsp import Linear

WIN=np.sin(np.pi*(np.arange(2*HOP)+.5)/(2*HOP))
WIDTH=np.array([2]*16+[3]*8+[5]*8+[8]*7+[9])
INDEX=np.repeat(np.arange(len(WIDTH)),WIDTH)
START=np.cumsum(WIDTH)-WIDTH
BANDS=len(WIDTH)
FEATURES=9

def pool(a):
    return np.add.reduceat(a,START,axis=-1)/WIDTH

def encode(spec,state=None):
    # All shapes end in (..., 3, 161) for delayed reference, mic, residual.
    x,d,e=np.moveaxis(spec,-2,0)
    pred=d-e
    power=pool(np.abs(np.stack([x,d,e,pred],axis=-2))**2)
    X,D,E,Y=np.moveaxis(power,-2,0)
    cross=pool(e*x.conj())
    obs=np.stack([X,E,cross.real,cross.imag],axis=-2)
    if state is None:
        smooth=lfilter([.16],[1,-.84],obs,axis=0)
    else:
        state[:]=.84*state+.16*obs
        smooth=state
    xx,ee,real,imag=np.moveaxis(smooth,-2,0)
    coh=np.sqrt((real*real+imag*imag)/((xx+1e-5)*(ee+1e-5)))
    lx,ld,le,ly=np.moveaxis(np.log(power+1.e-6)*.15+.85,-2,0)
    ratio=.15*np.log((ee+1.e-6)/(xx+1.e-6))
    return np.stack((lx,ld,le,ly,le-lx,le-ly,le-ld,coh,ratio),axis=-1).astype('f')

def analysis(data):
    data=np.pad(data,((0,0),(HOP,HOP)))
    blocks=np.lib.stride_tricks.sliding_window_view(data,HOP*2,axis=-1)[:,::HOP,:]
    return np.fft.rfft(blocks.transpose(1,0,2)*WIN)

def frontend(x,d):
    engine=Linear()
    a=np.empty_like(x)
    e=np.empty_like(d)
    for i in range(0,len(x),HOP):
        t=slice(i,i+HOP)
        a[t],e[t]=engine.step(x[t],d[t])
    return analysis(np.stack((a,d,e)))

def training_data(x,d,s):
    spec=frontend(x,d)
    E=spec[:,2]
    S=analysis(s[None])[:,0]
    # Band RMS statistics are sufficient to compute mask loss. Keep clean
    # speech and interference separate to penalize erroneous attenuation.
    teacher=np.sqrt(pool(np.abs(np.stack([S,E-S,E],-2))**2)).transpose(0,2,1)
    return np.concatenate((encode(spec),teacher),axis=-1).astype('float16')

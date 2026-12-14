"""Small causal residual suppressor, with one hop of WOLA overlap."""
import numpy as np
import torch
from torch import nn
from .features import BANDS,FEATURES,WIN,INDEX,encode
from . import HOP

class MaskNet(nn.Module):
    def __init__(self,hidden=96,local=False):
        super().__init__()
        self.spec=dict(hidden=hidden,local=local)
        self.encoder=nn.Sequential(nn.Linear(BANDS*FEATURES,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.rnn=nn.GRU(hidden,hidden,num_layers=2,batch_first=True)
        self.out=nn.Linear(hidden,BANDS)
        if local:
            self.ctx=nn.Linear(hidden,8*BANDS)
            self.decoder=nn.Sequential(nn.Linear(FEATURES+8,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x,h=None):
        z=self.encoder(x.flatten(2))
        y,h=self.rnn(z,h)
        logits=self.out(y)
        if self.spec['local']:
            ctx=self.ctx(y).unflatten(-1,(BANDS,8))
            logits=logits+self.decoder(torch.cat((x,ctx),-1)).squeeze(-1)
        return .008+.992*torch.sigmoid(logits),h

def load(path):
    ckpt=torch.load(path,weights_only=True,map_location='cpu')
    model=MaskNet(**ckpt['spec'])
    model.load_state_dict(ckpt['weights'])
    return model.eval()

class Post:
    def __init__(self,model):
        self.model=model
        self.prev=np.zeros((3,HOP))
        self.tail=None
        self.state=np.zeros((4,BANDS))
        self.h=None
        self.hang=0

    @torch.inference_mode()
    def step(self,x,d,e):
        block=np.stack([x,d,e])
        spectrum=np.fft.rfft(np.concatenate([self.prev,block],axis=-1)*WIN)
        self.prev=block
        f=encode(spectrum,self.state)
        mask,self.h=self.model(torch.from_numpy(f)[None,None],self.h)
        self.hang=30 if x@x>1.e-7 else max(0,self.hang-1)
        gain=mask[0,0].numpy()[INDEX] if self.hang else 1.
        time=np.fft.irfft(spectrum[-1]*gain)*WIN
        out=time[:HOP]+self.tail if self.tail is not None else np.empty(0)
        self.tail=time[HOP:]
        return out

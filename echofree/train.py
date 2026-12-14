"""Train, validate and resume locally. Selection uses a common validation objective."""
import argparse
from pathlib import Path
import math
import time
import json
import random
import os
import numpy as np
import torch
import psutil
from .model import MaskNet
from .features import FEATURES
from .prepare import CACHE
from .corpus import write_csv, CFG
from .fetch import checksum

def objective(m,t,voice=1.):
    # |m E - S|^2 = m^2 |E|^2 + |S|^2 - m (|E|^2+|S|^2-|E-S|^2)
    s,i,e=t.unbind(-1)
    err=(m*e).square()+s.square()-m*(e.square()+s.square()-i.square())
    # The extra term targets near speech attenuation, including low-energy words.
    penalty=(1-m).square()*s.square()
    cost=(err.clamp_min(0)+(voice-1)*penalty)/(s.square()+i.square()+.003).pow(.62)
    return cost.mean()*10

class Dataset:
    """Small shards, samples shuffled across files without loading the corpus into RAM."""
    def __init__(self,split,count):
        if split not in ('train','val'): raise ValueError(split)
        self.count=count
        self.files=[np.load(p,mmap_mode='r') for p in sorted((CACHE/split).glob('*.npy'))[:math.ceil(count/16)]]
        assert sum(len(a) for a in self.files)>=count
    def batches(self,size,device,seed=None):
        idx=np.arange(self.count)
        if seed is not None: np.random.default_rng(seed).shuffle(idx)
        for i in range(0,self.count,size):
            buf=np.stack([self.files[k//16][k%16] for k in idx[i:i+size]])
            data=torch.from_numpy(buf).to(device).float()
            yield data[...,:FEATURES],data[...,FEATURES:]

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def save(state,path):
    temp=path.with_suffix('.partial')
    torch.save(state,temp)
    temp.replace(path)

def train(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    run=Path('runs')/a.name
    run.mkdir(exist_ok=True,parents=True)
    model=MaskNet(hidden=a.hidden,local=a.local).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=a.lr*.08)
    count=a.count or CFG['train_examples']
    tr=Dataset('train',count)
    val=Dataset('val',CFG['val_examples'] if not a.smoke else 16)
    meta=dict(args={k:v for k,v in vars(a).items() if k!='resume'},examples=count,
              seconds=count*CFG['train_seconds'],parameters=sum(p.numel() for p in model.parameters()),
              device=torch.cuda.get_device_name(0) if device=='cuda' else device,
              torch=str(torch.__version__),cuda=torch.version.cuda,feature_hash=checksum(CACHE/'fingerprint.json'),
              script=checksum(__file__),model_code=checksum('echofree/model.py'))
    history=[]
    best=float('inf')
    if a.resume:
        assert json.loads((run/'config.json').read_text())==meta
        state=torch.load(run/'last.pt',weights_only=True,map_location=device)
        model.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        history=state['history']
        best=min(r['val_loss'] for r in history)
    else:
        if (run/'config.json').exists(): raise FileExistsError('Choose a new run name or --resume')
        (run/'config.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)
    sample=next(tr.batches(min(a.batch,count),device))[0]
    with torch.no_grad():
        for _ in range(4): model(sample)
    sync()
    for epoch in range(len(history)+1,a.epochs+1):
        start=time.perf_counter()
        lr=opt.param_groups[0]['lr']
        model.train()
        train_loss=torch.zeros((),device=device)
        for x,t in tr.batches(a.batch,device,a.seed+epoch):
            opt.zero_grad(set_to_none=True)
            m,_=model(x)
            loss=objective(m,t,a.voice)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            train_loss+=loss.detach()*len(x)
        sched.step()
        sync()
        duration=time.perf_counter()-start
        model.eval()
        total=0.
        with torch.inference_mode():
            for x,t in val.batches(a.batch,device):
                total+=objective(model(x)[0],t,1.5).item()*len(x)
        sync()
        val_loss=total/val.count
        row=dict(epoch=epoch,train_loss=train_loss.item()/count,val_loss=val_loss,lr=lr,
                 train_s=duration,total_s=time.perf_counter()-start,
                 peak_gpu_MiB=round(torch.cuda.max_memory_allocated()/2**20,2) if device=='cuda' else 0,
                 rss_MiB=round(psutil.Process().memory_info().rss/2**20,2))
        history.append(row)
        print(row,flush=True)
        weights=dict(spec=model.spec,weights=model.state_dict(),epoch=epoch)
        if val_loss<best:
            best=val_loss
            save(weights,run/'best.pt')
        save({**weights,'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'history':history},run/'last.pt')
        write_csv(run/'metrics.csv',history)
        plan='Resume from last.pt' if epoch<a.epochs else ('Check small-sample convergence' if a.smoke else 'Compare best.pt on frozen validation cases and inspect speech loss')
        (run/'next.txt').write_text(plan+'\n')
    return history

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--hidden',type=int,default=96)
    p.add_argument('--seed',type=int,default=413)
    p.add_argument('--count',type=int)
    p.add_argument('--voice',type=float,default=1.)
    p.add_argument('--lr',type=float,default=.0025)
    for flag in ('local','cpu','resume','smoke'):
        p.add_argument('--'+flag,action='store_true')
    train(p.parse_args())

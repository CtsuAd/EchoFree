"""Verify interruption recovery on a separate 4-epoch CPU sanity run."""
import argparse
import shutil
import os
import sys
from pathlib import Path
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from echofree import train

def exercise():
    original=Path.cwd()
    train.CACHE=train.CACHE.resolve()
    save=train.save
    def checkpoint(state,path):
        save(state,path)
        if path.name=='last.pt' and state['epoch']==2:
            raise InterruptedError('simulated exit after atomic second checkpoint')
    with tempfile.TemporaryDirectory(dir=original/'work') as folder:
        os.chdir(folder)
        try:
            Path('echofree').mkdir()
            shutil.copyfile(original/'echofree/model.py','echofree/model.py')
            a=argparse.Namespace(name='control',epochs=4,batch=8,hidden=32,local=True,seed=413,
                                 count=8,smoke=True,voice=2.,lr=.0025,cpu=True,resume=False)
            control=train.train(a)
            a.name='resumed'
            train.save=checkpoint
            try: train.train(a)
            except InterruptedError: pass
            finally: train.save=save
            a.resume=True
            restored=train.train(a)
            assert [r['train_loss'] for r in control]==[r['train_loss'] for r in restored]
            assert [r['val_loss'] for r in control]==[r['val_loss'] for r in restored]
            def weights(name):
                return torch.load('runs/'+name+'/last.pt',weights_only=True,map_location='cpu')['weights']
            u,v=weights('control'),weights('resumed')
            assert all(torch.equal(u[k],v[k]) for k in u)
            print('Recovery after epoch 2 matched uninterrupted CPU weights and losses at epoch 4')
        finally: os.chdir(original)

if __name__=='__main__': exercise()

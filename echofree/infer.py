"""Process a synchronized 16 kHz mono file pair on CPU. No device access."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import soundfile as sf
from . import FS
from .dsp import Stream

def infer(far,mic,out,method='hybrid',weights='weights/echofree.pt',block=1024):
    if block<=0: raise ValueError('Block size must be positive')
    if Path(out).resolve() in (Path(far).resolve(),Path(mic).resolve()):
        raise ValueError('Output must differ from both inputs')
    model=None
    if method=='hybrid':
        import torch
        from .model import load
        torch.set_num_threads(1)
        model=load(weights)
    st=Stream(method,model)
    with sf.SoundFile(far) as a,sf.SoundFile(mic) as b:
        if a.samplerate!=FS or b.samplerate!=FS or a.channels!=1 or b.channels!=1 or len(a)!=len(b):
            raise ValueError('Provide aligned mono files of equal length at 16 kHz')
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        # Float output avoids obscuring possible overload with PCM clipping.
        with sf.SoundFile(out,'w',samplerate=FS,channels=1,format='WAV',subtype='FLOAT') as y:
            for x,d in zip(a.blocks(blocksize=block),b.blocks(blocksize=block)):
                if not np.isfinite(x).all() or not np.isfinite(d).all(): raise ValueError('Non-finite input')
                y.write(st.push(x,d))
            y.write(st.finish())
            assert y.tell()==len(a)
            print(method,len(a),'samples ->',out)
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['far','mic','out']: p.add_argument(k)
    p.add_argument('--method',choices=['mic','nlms','mdf','hybrid'],default='hybrid')
    p.add_argument('--weights',default='weights/echofree.pt')
    p.add_argument('--block',default=1024,type=int)
    infer(**vars(p.parse_args()))

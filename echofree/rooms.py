"""Measured evaluation-only RIR subset + procedural room generator."""
import io
import zipfile
import numpy as np
from scipy.signal import lfilter
from . import FS
from .fetch import DATA, SLR, space, download

AIR=[1,2,7,9,12,13,14,18,19,21,23,30,32,34,40,41,42,58,71,84]

def fetch_rooms():
    space()
    url=SLR+'28/rirs_noises.zip'
    base=1302987927
    idx=download(url,DATA/'rir-idx.zip',span=(base,1311166222))
    offset=568703426
    body=download(url,DATA/'air.bin',span=(offset,575872593)).read_bytes()
    (DATA/'air').mkdir(exist_ok=True)
    with zipfile.ZipFile(idx) as z:
        entries=[f for f in z.infolist() if 'real_rir' in f.filename]
        # Translate central-directory offsets into the locally downloaded byte range.
        z.fp=io.BytesIO(body)
        z.start_dir=len(body)
        for i in AIR:
            f=entries[i]
            assert 'air_type1_air_binaural_' in f.filename
            f.header_offset+=base-offset
            f._end_offset+=base-offset
            (DATA/'air'/f.filename.split('/')[-1]).write_bytes(z.read(f))

def room(seed, rt, reflections=.58):
    rng=np.random.default_rng(seed)
    t=np.arange(int(FS*rt))/FS
    h=lfilter([1],[1,-.52],rng.normal(size=t.size))
    h*=np.exp(-6.908*t/rt)*np.minimum(t/.016,1)
    h[:65]=0
    h*=reflections/np.linalg.norm(h)
    for i,a in enumerate([.38,-.29,.18,-.14]):
        h[int(rng.integers(48,430))]+=a*rng.choice([-1,1])
    h[:4]=[1,.32,-.16,.07]
    return h/np.linalg.norm(h)

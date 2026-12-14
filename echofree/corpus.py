"""Index source files and construct the split protocol before method selection."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import correlate
from .fetch import DATA, SETS, FIELDS, SYNTH, GUIDS, checksum
from . import FS

CFG=json.loads(Path('configs/study.json').read_text())
ROOT=DATA/'LibriSpeech'
INDEX=Path('configs/sources.csv')
MSROOT=DATA/'microsoft'
def write_csv(p,rows):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def partition(folder,who):
    if folder=='test-clean': return 'test'
    if who in CFG['demo']: return 'demo'
    if who in CFG['val']: return 'val'
    return 'train'

def index():
    files=[]
    slices={}
    dupes=0
    for folder in SETS:
        for p in sorted((ROOT/folder).glob('*/*/*.flac')):
            who,chapter,_=p.stem.split('-')
            split=partition(folder,who)
            y,fs=sf.read(p,dtype='int16')
            assert fs==FS and y.ndim==1 and np.any(y)
            dec=hashlib.sha256(y.tobytes()).hexdigest()
            for i in range(0,len(y)-FS+1,FS//2):
                block=y[i:i+FS]
                if not np.any(block): continue
                sig=hashlib.blake2s(block.tobytes(),digest_size=16).digest()
                if sig in slices:
                    assert slices[sig]==split,('shared segment',p)
                    dupes+=1
                slices[sig]=split
            files.append(dict(split=split,speaker=who,chapter=chapter,key=p.stem,n=len(y),
                              path=p.relative_to(DATA).as_posix(),sha256=checksum(p),pcm_sha256=dec))
    validate(files)
    write_csv(INDEX,files)
    print('Distinct 1s windows',len(slices),'repeated within split',dupes)
    for a in ('train','val','test','demo'):
        items=[r for r in files if r['split']==a]
        print(a,len(set(r['speaker'] for r in items)),len(items),round(sum(r['n'] for r in items)/FS,2))
    rir=[]
    for p in sorted((DATA/'air').glob('*.wav')):
        a,fs=sf.read(p)
        assert fs==FS and a.ndim==2 and np.any(a[:,0])
        rir.append(dict(split='test',name=p.name,sha256=checksum(p),n=len(a),channel=0))
    assert len(rir)==CFG['test_pairs']==len(set(r['sha256'] for r in rir))
    write_csv('configs/rooms.csv',rir)

def validate(files):
    assert len(set(r['speaker'] for r in files))==80
    for col in ('speaker','chapter','key','sha256','pcm_sha256'):
        seen={}
        for r in files:
            assert seen.setdefault(r[col],r['split'])==r['split'],(col,r[col])
    assert len({r['key'] for r in files})==len(files)

def read_csv(p):
    with open(p,encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def ms_pair(g,case):
    x,d=[sf.read(MSROOT/'real'/f'{g}_{case}_{k}.wav')[0] for k in ['lpb','mic']]
    n=min(len(x),len(d))
    return x[:n],d[:n]

def check_ms():
    rows=[]
    for p in sorted(MSROOT.rglob('*.wav')):
        y,fs=sf.read(p)
        a=p.relative_to(MSROOT)
        assert fs==FS and y.ndim==1 and np.isfinite(y).all() and len(y)>FS
        assert checksum(p) in (DATA/'pointers'/a).read_text()
        rows.append(dict(path=a.as_posix(),fs=fs,n=len(y),sha256=checksum(p),nonzero=int(np.any(y))))
    assert len(rows)==len(GUIDS)*6+len(SYNTH)*4
    write_csv('configs/external.csv',rows)
    checks=[]
    for k in SYNTH:
        meta=next(r for r in read_csv(DATA/'msmeta.csv') if r['fileid']==str(k))
        x,e,s,d=[sf.read(next((MSROOT/'synthetic'/q).glob(f'*_{k}.wav')))[0] for q in FIELDS]
        assert len(x)==len(e)==len(s)==len(d)
        err=d-e-s*float(meta['nearend_scale'])
        checks.append(dict(id=k,scale=meta['nearend_scale'],n=len(d),mix_rmse=np.sqrt(np.mean(err**2)),
                           lag=int(abs(correlate(e,x)).argmax()-len(x)+1)))
    print('Synthetic integrity only',checks)
    write_csv('results/synthetic_check.csv',checks)

if __name__=='__main__':
    index()
    check_ms()

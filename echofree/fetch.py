"""Only download explicitly selected files. No git clone, recording or user directories."""
import csv
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import tarfile
import time
import requests

DATA = Path('data')
SETS = {'dev-clean':'42e2234ba48799c1f50f24a7926300a1','test-clean':'32fa31d27d2e1cad72775fee3f4849a9'}
SLR = 'https://www.openslr.org/resources/'
GUIDS = ['-2jLGNCgf0WDpKMY2iup7g','-3Jxai1udE6V32_c-aUJFA','-3kWiJ8CXU6ZtIZn1yf8bg',
         '-6J2UYFUOkCkA0FbNaRyOQ','-6ZM9_DKN0WHCo5oYppZhQ','-9OpPnj1J02C6RkA_o09dQ',
         '-9Qt1FJHC0afHFxhsdVzxw','-AQgRZRHXkKqI7jpf32Fyg']
SYNTH = [507,509]
FIELDS = ('farend_speech','echo_signal','nearend_speech','nearend_mic_signal')
MS = 'microsoft/AEC-Challenge/main/datasets/'
RAW = 'https://raw.githubusercontent.com/' + MS

def checksum(path, name='sha256'):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,name).hexdigest()

def space():
    DATA.mkdir(exist_ok=True)
    if shutil.disk_usage(DATA).free < 3_000_000_000:
        raise OSError('Need 3 GB free to prepare the research subset')

def download(url, path, check=None, span=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    def good(p):
        return p.is_file() and (not span or p.stat().st_size==span[1]-span[0]+1) and (
            not check or checksum(p,'sha256' if len(check)==64 else 'md5')==check)
    if good(path):
        return path
    part=path.with_suffix(path.suffix+'.partial')
    for i in range(5):
        try:
            hdr={'Range':'bytes=%d-%d'%span} if span else {}
            with requests.get(url,headers=hdr,stream=True,timeout=(12,65)) as r:
                r.raise_for_status()
                if span and (r.status_code!=206 or not r.headers['Content-Range'].startswith('bytes %d-%d/'%span)):
                    raise IOError('Archive requires HTTP range support')
                with part.open('wb') as f:
                    for block in r.iter_content(65536):
                        f.write(block)
            if not good(part):
                raise IOError('Checksum or length mismatch')
            part.replace(path)
            print(path, path.stat().st_size, flush=True)
            return path
        except (OSError,requests.RequestException) as e:
            if i==4: raise
            print(url,str(e)[:120],flush=True)
            time.sleep(1+i)
    raise RuntimeError

def libri(name):
    space()
    archive=download(SLR+'12/'+name+'.tar.gz',DATA/(name+'.tar.gz'),SETS[name])
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if member.isfile() and re.fullmatch(r'LibriSpeech/[\w./\-]+',member.name) and '..' not in member.name:
                dest=DATA/member.name
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists() or dest.stat().st_size!=member.size:
                    dest.write_bytes(tar.extractfile(member).read())

def microsoft():
    space()
    download(RAW+'synthetic/meta.csv',DATA/'msmeta.csv')
    paths=[f'synthetic/{s}/{s.removesuffix("_signal")}_fileid_{k}.wav' for k in SYNTH for s in FIELDS]
    paths+= [f'real/{g}_{case}_{ch}.wav' for g in GUIDS for case in
             ('farend_singletalk','doubletalk','farend_singletalk_with_movement') for ch in ('lpb','mic')]
    def one(p):
        pointer=download(RAW+p,DATA/'pointers'/p)
        h=re.search('oid sha256:([a-f0-9]{64})',pointer.read_text())[1]
        return download('https://media.githubusercontent.com/media/'+MS+p,DATA/'microsoft'/p,h)
    with ThreadPoolExecutor(4) as threads:
        jobs=[threads.submit(one,p) for p in paths]
        for job in jobs: job.result()

if __name__=='__main__':
    import sys
    for arg in sys.argv[1:] or [*SETS,'rir','ms']:
        if arg in SETS: libri(arg)
        elif arg=='ms': microsoft()
        elif arg=='rir':
            from .rooms import fetch_rooms
            fetch_rooms()
        else: raise ValueError(arg)

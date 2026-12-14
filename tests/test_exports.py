"""Distributable tests require only the published demo and checkpoint."""
import json
import re
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import pytest
from echofree import FS
from echofree.dsp import process
from echofree.model import load
from echofree.demo import SCENES, mix

ROOT=Path('site')
WEIGHTS=Path('weights/echofree.pt')

def test_assets():
    html=(ROOT/'index.html').read_text(encoding='utf8')
    assert 'autoplay' not in html
    for ref in re.findall(r'(?:src|href)="([^"]+)"',html):
        if ref.startswith('https://'): continue
        assert not ref.startswith('/') and (ROOT/ref).is_file()
    for file in ROOT.glob('*.js'):
        src=file.read_text(encoding='utf8')
        assert 'getUserMedia' not in src and 'fetch("http' not in src
        for path in re.findall(r"(?:from |Worker\()'([^']+)'",src):
            assert not path.startswith('/') and (file.parent/path).is_file()
    for c in SCENES:
        folder=ROOT/'audio'/c['id']
        obj=json.loads((folder/'source.json').read_text())
        assert obj['regions']==[list(t) for t in c['regions']]
        assert set(obj['tracks'])=={'far','near','mdf','nlms','hybrid','mic'}
        for k,h in obj['tracks'].items():
            p=folder/(k+'.wav')
            assert hashlib.sha256(p.read_bytes()).hexdigest()==h
            a=sf.info(p)
            assert a.channels==1 and a.samplerate==FS and a.frames==round(FS*c['duration'])
            assert a.subtype=='PCM_16'

def test_impulse_alignment():
    torch.set_num_threads(1)
    net=load(WEIGHTS)
    d=np.zeros(2527)
    d[[0,78,159,160,478,1200,-1]]=.3
    for m in ['nlms','mdf','hybrid']:
        y=process(d*0,d,m,net)
        np.testing.assert_allclose(d,y,atol=1e-12)

@pytest.mark.skipif(not Path('data/LibriSpeech/dev-clean').is_dir(),reason='optional source reconstruction')
def test_recompute_demo():
    torch.set_num_threads(1)
    net=load(WEIGHTS)
    for c in SCENES:
        folder=ROOT/'audio'/c['id']
        gain=json.loads((folder/'source.json').read_text())['scale']
        x,d,s,_=mix(c)
        for k in ['mic','nlms','mdf','hybrid','far','near']:
            y=x if k=='far' else s if k=='near' else process(x,d,k,net)
            raw=sf.read(folder/(k+'.wav'))[0]
            assert np.max(abs(raw-y*gain))<1.01/32768

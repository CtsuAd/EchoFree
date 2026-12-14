import numpy as np
import torch
from echofree.model import MaskNet
from echofree.features import frontend,encode,WIN,INDEX
from echofree.dsp import Stream,process
from echofree import HOP
torch.set_num_threads(1)

class Unity:
    def __call__(self,x,h):
        return torch.ones((1,1,40)),h

def test_unity_and_latency():
    d=np.random.default_rng(8).normal(size=16037)*.05
    for n in [0,1,159,160,161,16037]:
        y=process(d[:n]*0,d[:n],'hybrid',Unity())
        np.testing.assert_allclose(d[:n],y,atol=1e-12)
    st=Stream('hybrid',Unity())
    assert st.push(d[:HOP],d[:HOP]).size==0
    assert st.push(d[:HOP],d[:HOP]).size==HOP
    assert st.finish().size==HOP
    assert st.finish().size==0

def test_feature_equivalence():
    x=np.random.default_rng(7).normal(size=16000)*.08
    d=np.roll(x,153)*.6
    sp=frontend(x,d)
    state=np.zeros((4,40))
    features=encode(sp)
    online=np.stack([encode(frame,state) for frame in sp])
    np.testing.assert_allclose(online,features,atol=2e-7)
    for local in [False,True]:
        net=MaskNet(local=local).eval()
        with torch.inference_mode():
            a,_=net(torch.from_numpy(features)[None])
            assert torch.all((a>=.008)&(a<=1.))
            time=np.fft.irfft(a[0].numpy()[:,INDEX]*sp[:,2])*WIN
            expected=(time[:-1,HOP:]+time[1:,:HOP]).reshape(-1)
            stream=process(x,d,'hybrid',net)
            np.testing.assert_allclose(stream,expected,atol=3e-7)
            # Future samples outside the one-hop overlap cannot affect emitted audio.
            z=d.copy()
            z[61*HOP:]=0
            assert np.array_equal(process(x,z,'hybrid',net)[:60*HOP],stream[:60*HOP])
            st=Stream('hybrid',net)
            for _ in range(2):
                chunks=[st.push(x[i:i+77],d[i:i+77]) for i in range(0,len(x),77)]
                assert np.array_equal(np.concatenate(chunks+[st.finish()]),stream)
                st.reset()

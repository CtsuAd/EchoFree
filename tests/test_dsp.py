import numpy as np
import pytest
from echofree import FS,HOP
from echofree.dsp import Stream, process, Linear, MDF, nlms, MAX_DELAY
from echofree.metrics import speech, scores, db, recovery
from echofree.mix import rms

def pair(seconds=3,delay=727):
    x=np.random.default_rng(12).standard_normal(FS*seconds)*.046
    return x,.67*np.pad(x,(delay,0))[:len(x)]

def test_linear_convolution():
    rng=np.random.default_rng(14)
    x=rng.normal(size=99*HOP)
    h=rng.normal(size=14*HOP+57)*.003
    h[0]=1
    h[HOP-1]=.32
    m=MDF()
    m.set_ir(h)
    y=np.concatenate([m.predict(block) for block in x.reshape(-1,HOP)])
    np.testing.assert_allclose(y,np.convolve(x,h)[:len(x)],atol=2e-13)

def test_identification_and_gradient_constraint():
    x,d=pair(4,13)
    w=np.zeros(64)
    y=nlms(x,d,w,np.zeros(64),.31)
    assert abs(w[13]-.67)<1e-8 and rms(y[-FS:])<1e-7
    m=MDF()
    err=[]
    for a,b in zip(x.reshape(-1,HOP),d.reshape(-1,HOP)):
        e=b-m.predict(a)
        m.adapt(e,.58)
        err.extend(e)
    ir=np.fft.irfft(m.W,axis=1)
    assert abs(ir[0,13]-.67)<.005
    assert np.max(abs(ir[:,HOP:]))<1e-12
    assert rms(np.array(err)[-FS:])<.0005

@pytest.mark.parametrize('delay',[0,17,2100,MAX_DELAY])
def test_known_delay(delay):
    x,d=pair(delay=delay)
    st=Stream('mdf')
    y=st.push(x,d)
    assert st.linear.delay.lag==delay
    assert rms(y[-FS:])<.05*rms(d[-FS:])

@pytest.mark.parametrize('m',['nlms','mdf','half','mute','mic'])
def test_stream_lengths_reset(m):
    x,d=pair()
    for n in [0,1,47,159,160,161,2833,16037]:
        target=process(x[:n],d[:n],m)
        st=Stream(m)
        chunks=[st.push(x[i:i+89][:n-i],d[i:i+89][:n-i]) for i in range(0,n,89)]
        got=np.concatenate(chunks+[st.finish(),st.finish()])
        assert len(got)==n and np.isfinite(got).all()
        np.testing.assert_allclose(got,target,atol=1e-10)
        st.reset()
        assert np.array_equal(np.r_[st.push(x[:n],d[:n]),st.finish()],target)
    with pytest.raises(RuntimeError):st.push(x,d)
    with pytest.raises(ValueError):Stream().push(x,d[:-1])

def test_far_absent_and_double_talk():
    x,d=pair(6)
    s=np.random.default_rng(21).normal(size=len(d))*.13
    s[:FS*2]=0
    for m in ('nlms','mdf'):
        np.testing.assert_array_equal(process(0*x,s,m),s)
    on=process(x,d+s,'mdf')
    off=process(x,d+s,'mdf',protect=False)
    assert rms((on-s)[-FS:])<rms((off-s)[-FS:])
    assert rms(on[-FS:])>.8*rms(s[-FS:])

def test_relock():
    x,d=pair(6)
    d[FS*3:]=pair(6,2243)[1][FS*3:]
    st=Stream()
    a=st.push(x[:FS*3],d[:FS*3])
    assert st.linear.delay.lag==727
    b=st.push(x[FS*3:],d[FS*3:])
    assert st.linear.delay.lag==2243
    assert rms(a[-FS:])<.002 and rms(b[-FS:])<.002

def test_metric_guards():
    x,s=pair()
    db1,_=speech(x+s,s)
    db2,_=speech(.5*(x+s),s)
    assert db1==pytest.approx(db2)
    assert scores(s,s*.5,s)['voice_db']==pytest.approx(-6.0206,abs=.001)
    assert speech(x*0,s)==(None,None)
    assert db(1,0) is None and speech(x,s*0)==(None,None)
    assert recovery([],5)==(5.,0)

def test_no_future():
    x,d=pair()
    a=process(x,d)
    d[123*HOP:]=0
    assert np.all(a[:123*HOP]==process(x,d)[:123*HOP])

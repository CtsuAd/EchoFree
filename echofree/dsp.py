"""Causal block AEC. The only inputs are loopback x and microphone d."""
import numpy as np
from numba import njit
from scipy.fft import rfft, irfft
from . import FS, HOP

MAX_DELAY=4000
TAPS=768
PARTS=16
EPS=1e-9

@njit(cache=True)
def nlms(x,d,w,memory,mu,reg=.002):
    """Newest sample first. Frozen weights still predict during double talk."""
    e=np.empty_like(x)
    for i in range(len(x)):
        for j in range(len(w)-1,0,-1):
            memory[j]=memory[j-1]
        memory[0]=x[i]
        power=reg
        y=0.
        for j in range(len(w)):
            y+=w[j]*memory[j]
            power+=memory[j]*memory[j]
        e[i]=d[i]-y
        u=mu*e[i]/power
        if u:
            for j in range(len(w)):
                w[j]+=u*memory[j]
    return e

class MDF:
    """Uniformly partitioned overlap-save filter. Each gradient is projected
    onto the first B samples of a 2B transform, forbidding circular wrap."""
    def __init__(self,b=HOP,p=PARTS,weighted=True):
        self.prior=(.02+.28*np.exp(-np.arange(p)/3.2))[:,None]
        self.prior[0]=1.
        self.weighted=weighted
        self.b=b
        self.prev=np.zeros(b)
        self.X=np.zeros((p,b+1),complex)
        self.W=np.zeros_like(self.X)

    def set_ir(self,h):
        if len(h)>self.b*len(self.W): raise ValueError("FIR too long")
        blocks=np.pad(h,(0,self.b*len(self.W)-len(h))).reshape(-1,self.b)
        self.W=rfft(blocks,2*self.b)

    def predict(self,x):
        self.X[1:]=self.X[:-1]
        self.X[0]=rfft(np.concatenate((self.prev,x)))
        self.prev=x.copy()
        return irfft((self.X*self.W).sum(0))[self.b:]

    def adapt(self,e,mu):
        if mu<=0: return
        spec=rfft(np.concatenate((np.zeros(self.b),e)))
        weight=self.prior if self.weighted else 1.
        power=((self.X.real**2+self.X.imag**2)*weight).sum(0)
        # Regularize weak bands. The prior speeds learning near the direct path.
        ridge=(.009+.004*power.mean()) if self.weighted else (.002+.003*power.mean())
        grad=self.X.conj()*weight*(mu*spec/(power+ridge))
        constrained=irfft(grad)
        constrained[:,self.b:]=0
        self.W+=rfft(constrained)

class Delay:
    """Regularized GCC-PHAT on past samples, probed every 60 ms."""
    def __init__(self):
        self.x=np.zeros(9600)
        self.d=np.zeros(4800)
        self.age=0
        self.lag=None
        self.shift=0
        self.conf=0.
        self.last=0

    def step(self,x,d):
        self.age+=1
        for buf,s in [(self.x,x),(self.d,d)]:
            buf[:-HOP]=buf[HOP:]
            buf[-HOP:]=s
        changed=False
        if self.age%6==0:
            # d is left-padded, so positive correlation lags identify echo delay.
            m=rfft(np.pad(self.d,(4800,0)),16384)
            cross=m*rfft(self.x,16384).conj()
            a=np.abs(cross)
            corr=np.abs(irfft(cross/(a+.12*a.mean()+1e-7))[:MAX_DELAY+1])
            lag=int(corr.argmax())
            score=corr[lag]/(.0001+np.sqrt(np.mean(corr*corr)))
            self.conf=float(score)
            if score>9 and corr[lag]>.016:
                if self.lag is None or abs(self.lag-lag)>50:
                    if self.lag is None or score>15 or abs(self.last-lag)<8:
                        self.lag=lag
                        self.shift=max(0,lag-40)
                        changed=True
                self.last=lag
        i=len(self.x)-self.shift
        return self.x[i-HOP:i].copy(),changed

class Linear:
    def __init__(self,method='mdf',protect=True):
        self.method=method
        self.protect=protect
        self.delay=Delay()
        self.reset_filter()

    def reset_filter(self):
        self.mdf=MDF(weighted=self.method!='uniform')
        self.w=np.zeros(TAPS)
        self.mem=np.zeros(TAPS)
        self.px=self.pd=self.pe=0.
        self.mu=0.
        self.blocks=0

    def warm_start(self):
        """Regularized transfer estimate on 160 ms of already observed sound."""
        n=2560
        end=len(self.delay.x)-self.delay.shift
        x=self.delay.x[end-n:end]
        d=self.delay.d[-n:]
        w=np.hanning(n)
        X=rfft(x*w,4096)
        D=rfft(d*w,4096)
        p=abs(X)**2
        h=irfft(X.conj()*D/(p+.012*p.mean()+1e-4))[:800]
        h[96:]*=np.linspace(.53,0,len(h)-96)
        pred=irfft(rfft(x,4096)*rfft(h,4096))[:n]
        # Only accept a stable fit. A poor fit can be near-end speech.
        g=min(1.35,(pred@d)/(pred@pred+1e-8))
        if g>.1 and (g*pred-d)@(g*pred-d)<.78*(d@d) and np.linalg.norm(h)*g<3.:
            self.mdf.set_ir(g*h)

    def step(self,x,d):
        a,changed=self.delay.step(x,d)
        if changed:
            self.reset_filter()
            if self.method in ('mdf','hybrid','warm'): self.warm_start()
        px=a@a/HOP
        pd=d@d/HOP
        self.px=.8*self.px+.2*px
        self.pd=.8*self.pd+.2*pd
        # Compare mic energy to delayed reference and previous residual.
        # With no confidently acquired lag, keep listening without adapting.
        on=px>1e-7 and self.delay.lag is not None
        rate=1. if on else 0.
        if on and self.protect:
            instant=pd/(px+.15*self.px+EPS)
            ratio=self.pd/(self.px+EPS)
            rate=min(1.,2.0/max(.01,ratio),3./max(.01,instant))
            if self.blocks>20 and self.delay.conf<10: rate*=.06
        if self.method=='nlms':
            self.mu=.34*rate
            e=nlms(a,d,self.w,self.mem,self.mu)
        else:
            y=self.mdf.predict(a)
            e=d-y
            if on and self.protect and self.blocks>20:
                r=(e@e)/(y@y+HOP*1e-7)
                rate*=min(1.,.45/max(r,.001))
            self.mu=(.68 if self.method=='uniform' else .52)*rate
            self.mdf.adapt(e,self.mu)
            if self.method in ('mdf','hybrid') and e@e>1.5*(d@d)+1e-7:
                # Do not inject a stale echo estimate during a path change.
                e=d.copy()
        self.blocks+=int(on)
        return a,e

class Stream:
    """push returns only complete, time-aligned samples. finish drains WOLA
    and trims padding, and reset starts an independent file."""
    def __init__(self,method='mdf',model=None,protect=True):
        if method not in ('mic','mute','half','nlms','mdf','hybrid','uniform','weighted','warm'): raise ValueError(method)
        self.method,self.model,self.protect=method,model,protect
        self.reset()

    def reset(self):
        self.linear=Linear(self.method,self.protect)
        self.post=None
        if self.method=='hybrid':
            from .model import Post
            self.post=Post(self.model)
        self.pending=np.zeros((2,0))
        self.n=self.sent=0
        self.done=False

    def _block(self,x,d):
        if self.method=='mic': return d
        if self.method=='mute': return 0*d
        if self.method=='half': return .5*d
        a,e=self.linear.step(x,d)
        return e if self.post is None else self.post.step(a,d,e)

    def push(self,x,d):
        if self.done: raise RuntimeError('reset after finish')
        if np.ndim(x)!=1 or np.shape(x)!=np.shape(d): raise ValueError('expected a mono pair of equal length')
        self.n+=len(x)
        data=np.concatenate((self.pending,np.stack((x,d))),axis=1)
        stop=data.shape[1]//HOP*HOP
        self.pending=data[:,stop:].copy()
        out=[self._block(*data[:,i:i+HOP]) for i in range(0,stop,HOP)]
        if not out: return np.empty(0)
        y=np.concatenate(out)
        self.sent+=len(y)
        return y

    def finish(self):
        if self.done: return np.empty(0)
        self.done=True
        out=[np.empty(0)]
        if self.pending.shape[1]:
            out.append(self._block(*np.pad(self.pending,((0,0),(0,HOP-self.pending.shape[1])))))
        if self.post and self.n:
            z=np.zeros(HOP)
            out.append(self.post.step(z,z,z))
        return np.concatenate(out)[:self.n-self.sent]

def process(x,d,method='mdf',model=None,protect=True):
    st=Stream(method,model,protect)
    return np.concatenate((st.push(x,d),st.finish()))

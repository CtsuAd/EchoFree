"""Post-freeze descriptive diagnostics. No parameters fed back into inference."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import next_fast_len, rfft, irfft
from .corpus import read_csv,write_csv,ms_pair,GUIDS,MSROOT
from . import FS,HOP
from .mix import rms
from .dsp import PARTS

def check():
    rows=read_csv('results/test/devices.csv')
    dev=[]
    for i,g in enumerate(GUIDS):
        for c in ('farend_singletalk','doubletalk','farend_singletalk_with_movement'):
            x,d=ms_pair(g,c)
            nfft=next_fast_len(2*len(x))
            p=rfft(d,nfft)*rfft(x,nfft).conj()
            corr=irfft(p/(abs(p)+.03*abs(p).mean()+1.e-12),nfft)
            v=np.abs(np.r_[corr[-FS//2:],corr[:FS//2+1]])
            lag=(np.argmax(v)-FS//2)/16
            r=next(r for r in rows if int(r['group'])==i and r['case']=='device_'+c and r['method']=='hybrid')
            counts=[sf.info(MSROOT/'real'/f'{g}_{c}_{k}.wav').frames for k in ['lpb','mic']]
            dev.append(dict(group=i,case=c,lpb_n=counts[0],mic_n=counts[1],trimmed=abs(counts[0]-counts[1]),
                            correlation_peak_ms=lag,peak_to_rms=v.max()/rms(v),hybrid_output_db=r['output_db']))
    write_csv('results/device_checks.csv',dev)
    test=read_csv('results/test/trials.csv')
    rooms=[]
    for i,item in enumerate(read_csv('configs/rooms.csv')):
        h=sf.read('data/air/'+item['name'])[0][:2*FS,0]
        peak=int(np.argmax(abs(h)))
        frac=(h[peak+PARTS*HOP:]**2).sum()/(h**2).sum()
        r=next(r for r in test if r['case']=='measured' and r['method']=='hybrid' and int(r['group'])==i)
        rooms.append(dict(group=i,room=item['name'],after_peak_160ms_energy=frac,hybrid_si=r['si_improvement_db'],voice=r['voice_db']))
    write_csv('results/air_checks.csv',rooms)
    print('Tail fraction and quality, descriptive correlation',
          np.corrcoef([[float(r[k]) for r in rooms] for k in ('after_peak_160ms_energy','hybrid_si')])[0,1])
    clips=[]
    for a,b in [(0,3.2),(.75,1.2)]:
        t=slice(round(a*FS),round(b*FS))
        s=sf.read('site/audio/soft/near.wav')[0][t]
        d=sf.read('site/audio/soft/mic.wav')[0][t]
        A=np.stack([s,d-s,np.ones(len(s))],1)
        for k in ('mic','nlms','mdf','hybrid'):
            y=sf.read('site/audio/soft/'+k+'.wav')[0][t]
            gain=float(np.linalg.lstsq(A,y,rcond=None)[0][0])
            clips.append(dict(start=a,end=b,track=k,joint_voice_db=20*np.log10(abs(gain)),error_dbfs=20*np.log10(rms(y-s))))
    write_csv('results/soft_checks.csv',clips)

if __name__=='__main__': check()

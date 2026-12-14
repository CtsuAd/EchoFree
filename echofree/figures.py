"""Rebuild paper figures and training ledger from measured CSV files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .corpus import read_csv,write_csv
from .fetch import checksum

OUT=Path('docs/images')
OUT.mkdir(exist_ok=True,parents=True)
RESULT=Path('results/test')
INK='#162b39'
TEAL='#007e70'
GOLD='#b56d10'
BLUE='#356ba9'
GRAY='#6d7681'
COLORS={'nlms':GOLD,'mdf':BLUE,'hybrid':TEAL}
NAMES={'nlms':'NLMS','mdf':'Frequency-domain','hybrid':'Hybrid'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#c3cfd2','axes.labelcolor':INK,'axes.titlecolor':INK,
                     'axes.titleweight':'bold','text.color':INK,'xtick.color':INK,'ytick.color':INK,'ytick.major.size':0,
                     'figure.facecolor':'#fafbfa','axes.facecolor':'#fafbfa','axes.axisbelow':True,
                     'legend.frameon':False,'grid.color':'#d9e1e1','grid.linewidth':.7})

def export(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=172,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

def training():
    ledger=[]
    fig,(ax,b)=plt.subplots(1,2,figsize=(11.8,4.2),layout='constrained')
    names=['global','local','voice','balanced','compact']
    for name,label,color in zip(names,['Global','Local','Voice ×2  (selected)','Voice ×1.5','Compact'],[GRAY,BLUE,TEAL,GOLD,'#795694']):
        run=Path('runs')/name
        meta=json.loads((run/'config.json').read_text())
        rows=read_csv(run/'metrics.csv')
        val=[float(v['val_loss']) for v in rows]
        best=1+int(np.argmin(val))
        ax.plot(range(1,len(val)+1),val,label=label,color=color,lw=2.4 if name=='voice' else 1.3)
        ax.scatter(best,min(val),color=color,s=28)
        summary=read_csv('results/val_'+name+'/summary.csv')
        def metric(c,m):
            return float(next(r['mean'] for r in summary if r['case']==c and r['metric']==m and
                              r['method']=='hybrid' and r['reference']=='absolute'))
        cases=['double-6','double0','double+6','hall']
        si=np.mean([metric(c,'si_improvement_db') for c in cases])
        voice=np.mean([metric(c,'voice_db') for c in cases])
        short=[float(r['gain_db']) for r in read_csv('results/validation_words.csv') if r['model']==name]
        p05=np.percentile(short,5)
        b.scatter(si,p05,color=color,s=74)
        offsets={'global':(-1,10),'local':(-32,12),'voice':(-40,-18),'balanced':(8,-5),'compact':(-42,13)}
        b.annotate(label,(si,p05),xytext=offsets[name],textcoords='offset points',color=color,fontsize=9)
        ledger.append(dict(name=name,best_epoch=best,min_validation=min(val),parameters=meta['parameters'],
                           train_s=sum(float(v['train_s']) for v in rows),total_s=sum(float(v['total_s']) for v in rows),
                           peak_mib=max(float(v['peak_gpu_MiB']) for v in rows),mean_si=si,voice=voice,retention_p05=p05,
                           short_windows=len(short),below_minus6=sum(v< -6 for v in short),best_sha=checksum(run/'best.pt') if (run/'best.pt').exists() else ''))
    ax.set(title='Validation loss across 160 clips',xlabel='Training epoch',ylabel='Common loss   ·   lower is better',xlim=(1,25))
    ax.grid(axis='y')
    ax.legend(fontsize=9)
    b.set(title='Short-window speech retention',xlabel='Mean SI-SDR improvement (dB)',ylabel='5th percentile of projected near level (dB)',xlim=(13.34,14.08),ylim=(-4.15,-2.35))
    b.grid()
    export(fig,'validation')
    write_csv('results/training.csv',ledger)

def forest():
    rows=read_csv(RESULT/'summary.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.1),layout='constrained')
    cases=['double-6','double0','double+6','hall','measured']
    for ax,key,title in [(a,'si_improvement_db','SI-SDR improvement over mic'),(b,'voice_db','Projected near-end level')]:
        for j,m in enumerate(COLORS):
            pts=[next(r for r in rows if r['case']==c and r['method']==m and r['metric']==key and r['reference']=='absolute') for c in cases]
            y=np.arange(5)+(j-1)*.20
            mean,lo,hi=np.array([[float(r[k]) for r in pts] for k in ['mean','lo95','hi95']])
            ax.errorbar(mean,y,xerr=[mean-lo,hi-mean],fmt='o',markersize=5,capsize=2.6,color=COLORS[m],label=NAMES[m])
        ax.set_yticks(range(5),['Weak near   −6 dB','Equal level','Strong near   +6 dB','Long reverb','Measured room'])
        ax.axvline(0,color=GRAY,lw=1,ls='--')
        ax.set_ylim(4.6,-.6)
        ax.set_xlabel('dB')
        ax.grid(axis='x')
        ax.set_title(title,pad=12)
    a.legend(ncol=3,loc='upper center',bbox_to_anchor=(1.17,-.17))
    export(fig,'quality')

def timeline():
    records=read_csv(RESULT/'windows.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.25),layout='constrained',sharey=True)
    for ax,case,title in zip(axes,['far','change'],['Far end only','Echo path changes at 5 s']):
        for m in COLORS:
            vs=[r for r in records if r['case']==case and r['method']==m and r['erle_db']]
            x=np.arange(.25,10.1,.25)
            vals=[np.array([float(v['erle_db']) for v in vs if float(v['end_s'])==t]) for t in x]
            y=np.array([np.median(v) if len(v) else np.nan for v in vals])
            ax.plot(x-.125,y,color=COLORS[m],lw=1.8,label=NAMES[m])
        if case=='change':ax.axvline(5,color=GRAY,ls='--',lw=1.2)
        ax.axhline(10,lw=1,color=GRAY,ls=':')
        ax.grid(axis='y')
        ax.set_title(title,pad=12)
        ax.set_xlim(0,10)
        ax.set_xlabel('Time (s)')
    axes[0].set_ylabel('Median active-window ERLE (dB)')
    axes[1].legend(loc='center right',fontsize=9)
    export(fig,'recovery')

def failure():
    import soundfile as sf
    fig,axes=plt.subplots(3,1,figsize=(10,4.8),layout='constrained',sharex=True,sharey=True)
    for a,k,l,c in zip(axes,['near','mdf','hybrid'],['Near target','Frequency-domain','Hybrid'],[INK,BLUE,TEAL]):
        x=sf.read('site/audio/soft/'+k+'.wav')[0][:51200]
        t=np.arange(len(x))/16000
        a.axvspan(.75,1.2,color='#f5c16f',alpha=.36)
        a.plot(t,x,lw=.5,color=c)
        a.set_ylabel(l,rotation=0,labelpad=65,va='center')
        a.set_yticks([-.4,0,.4])
        a.set_xlim(0,3.2)
        a.grid(axis='x')
    axes[0].set_title('Quiet voice   /   the first words are attenuated',pad=10)
    axes[-1].set_xlabel('Time (s)   ·   same amplitude scale on each track')
    export(fig,'failure')

def learning():
    fig,axes=plt.subplots(2,3,figsize=(11.8,5.3),layout='constrained')
    for ax,name,label in zip(axes.ravel(),['smoke','global','local','voice','balanced','compact'],
                              ['Small-sample check','Global','Local','Voice ×2  (selected)','Voice ×1.5','Compact']):
        rows=read_csv(Path('runs')/name/'metrics.csv')
        for key,c,legend in [('train_loss',BLUE,'Training'),('val_loss',TEAL,'Validation')]:
            ax.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],c=c,label=legend)
        ax.set_title(label,pad=7)
        ax.grid(axis='y')
        ax.set_xlabel('Epoch')
        if name=='smoke': ax.legend(fontsize=8)
    export(fig,'learning')

if __name__=='__main__':
    training();forest();timeline();failure();learning()

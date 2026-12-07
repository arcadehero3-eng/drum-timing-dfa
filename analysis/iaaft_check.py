import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd, pretty_midi
from dfa_lib import drum_notes, onsets, fit_grid, deviations, dfa_range, dfa, VOICES, MIN_EVENTS
from surrogates import iaaft
from scipy.stats import wilcoxon
import sys; B=(sys.argv[1] if len(sys.argv)>1 else 'drumdfa').rstrip('/')+'/'  # folder of the 44-piece held-out run
man=pd.read_csv(B+'inputs/manifest.csv')
rng=np.random.default_rng(5)
def series(path,bpm,tmax=300):
    notes=[n for n in drum_notes(path) if n[0]<tmax]
    out={}
    for v,ps in VOICES.items():
        t=onsets(notes,ps)
        if len(t)<MIN_EVENTS: continue
        st,ph=fit_grid(t,bpm)
        d=deviations(t,st,ph)
        per_bar=len(d)/max(1e-9,(t[-1]-t[0])/(16*st)); per2=max(4,int(round(2*per_bar)))
        if len(d)>=MIN_EVENTS and d.std()>=1: out[v]=(d,per2)
    return out
def endmatch(d, per2):
    # Schreiber & Schmitz 2000: choose sub-series minimizing end mismatch (value and slope), keep >=90% length
    n=len(d); m=int(0.9*n); best=(np.inf,0,n)
    for a in range(0,n-m+1,1):
        for b in range(a+m,n+1, max(1,(n-a-m)//20 or 1)):
            x=d[a:b]; j=(x[0]-x[-1])**2+((x[1]-x[0])-(x[-1]-x[-2]))**2
            if j<best[0]: best=(j,a,b)
    return d[best[1]:best[2]]
def ashort(d,per2): return dfa_range(d,4,per2)
rows=[]
for _,r in man.iterrows():
    S=series(B+f'outputs/human/{r.id}.mid',r.bpm)
    for v,(d,per2) in S.items():
        row=dict(id=r.id,voice=v,h=ashort(d,per2),hl=dfa_range(d,2*per2,len(d)//4))
        # B: direct IAAFT on analysed series (mean of 5)
        row['direct']=np.mean([ashort(iaaft(d,rng),per2) for _ in range(5)])
        e=endmatch(d,per2); row['h_em']=ashort(e,per2)
        row['direct_em']=np.mean([ashort(iaaft(e,rng),per2) for _ in range(5)])
        row['jump']=abs(d[0]-d[-1])/d.std()
        rows.append(row)
    # A: pipeline, re-timing quantized notes like surrogates.py
df=pd.DataFrame(rows); df.to_csv('iaaft_direct.csv',index=False)
for v in VOICES:
    x=df[df.voice==v]
    print(v,len(x),'human',round(x.h.median(),3),'IAAFT direct',round(x.direct.median(),3),'diff',round((x.direct-x.h).median(),3),'p',f"{wilcoxon(x.direct,x.h).pvalue:.2g}",
      '| endmatched human',round(x.h_em.median(),3),'IAAFT em',round(x.direct_em.median(),3),'diff',round((x.direct_em-x.h_em).median(),3),'p',f"{wilcoxon(x.direct_em,x.h_em).pvalue:.2g}")

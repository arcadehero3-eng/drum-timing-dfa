import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from dfa_lib import drum_notes, onsets, fit_grid, deviations, VOICES, MIN_EVENTS, PATTERN_PERIOD, window_patterns, cluster_windows, OFFGRID_MS
import sys; B=(sys.argv[1] if len(sys.argv)>1 else 'drumdfa').rstrip('/')+'/'  # folder of the 44-piece held-out run
man=pd.read_csv(B+'inputs/manifest.csv'); R=[]
for _,r in man.iterrows():
    ref=drum_notes(B+f'inputs/quantized/{r.id}.mid')
    lab=cluster_windows(window_patterns(ref,r.step_s,r.phase_s))
    for m in ['human','groovae']:
        notes=[n for n in drum_notes(B+f'outputs/{m}/{r.id}.mid') if n[0]<300]
        for v,ps in VOICES.items():
            t=onsets(notes,ps)
            if len(t)<MIN_EVENTS: continue
            st,ph=fit_grid(t,r.bpm)
            d,k=deviations(t,st,ph,remove_pattern=True,return_k=True)
            if d.std()<1: continue
            kr=np.round((t-r.phase_s)/r.step_s).astype(int)
            raw=(t-ph-np.round((t-ph)/st)*st)*1000; kr=kr[np.abs(raw)<OFFGRID_MS]
            bar=kr//16; win=kr//PATTERN_PERIOD
            df=pd.DataFrame(dict(d=d,bar=bar,win=win))
            bm=df.groupby('bar').agg(d=('d','mean'),win=('win','first'),n=('d','size'))
            bm=bm[bm.n>=3]; bm['c']=bm.win.map(lambda w: lab.get(w,-1))
            bm=bm[bm.c>=0]
            if len(bm)<10: continue
            cm=bm.groupby('c').d.transform('mean'); cnt=bm.groupby('c').d.transform('size')
            ok=cnt>=2
            share=1-((bm.d-cm)[ok]**2).sum()/((bm.d[ok]-bm.d[ok].mean())**2).sum()
            R.append(dict(id=r.id,method=m,voice=v,share=share,nbars=int(ok.sum())))
df=pd.DataFrame(R)
print(df.groupby(['voice','method']).share.agg(['median','count']).round(2))

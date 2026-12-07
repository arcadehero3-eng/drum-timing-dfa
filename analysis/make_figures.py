import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
import sys; U=(sys.argv[1] if len(sys.argv)>1 else '.').rstrip('/')+'/'  # folder that contains drumdfa/ and drumdfa_full/
# Fig 1: F(n) curves, hi-hat, full GMD, plain
c=pd.read_csv(U+'drumdfa_full/results/dfa_curves.csv'); c=c[(c.voice=='hihat_ride')&(c['mode']=='plain')]
cols=[x for x in c.columns if x.startswith('F_')]; bars=np.array([float(x[2:-4]) for x in cols])
spec=[('human','Human (n=%d)','k','-','o',2.0),('amt_music-medium-800k','AMT medium (n=%d)','C0','-','s',1.4),
      ('amt_music-small-800k','AMT small (n=%d)','C0','--','^',1.0),('pink08','1/f humanizer','0.55','-','.',0.9),
      ('white','White humanizer','0.75','-','.',0.9)]
fig,ax=plt.subplots(figsize=(3.3,2.45))
for m,lab,col,ls,mk,lw in spec:
    g=c[c.method==m][cols]; g=g[g.notna().sum(axis=1)>=6]
    med=g.median(); ok=med.notna().values & (g.notna().sum().values>=20)
    Gn=g.values/g.values[:,[0]]; y=np.nanmedian(Gn,axis=0)[ok]
    ax.loglog(bars[ok],y,ls=ls,marker=mk,color=col,lw=lw,ms=3,label=lab%len(g) if '%d' in lab else lab)
    if m in ('human','amt_music-medium-800k'):
        G=Gn[:,ok]; rng=np.random.default_rng(0)
        bs=np.array([np.nanmedian(G[rng.integers(0,len(G),len(G))],axis=0) for _ in range(1000)])
        ax.fill_between(bars[ok],np.nanpercentile(bs,2.5,axis=0),np.nanpercentile(bs,97.5,axis=0),color=col,alpha=0.18,lw=0)
ax.axvspan(2,4,color='0.93',lw=0,zorder=0)
for b in (2,4): ax.axvline(b,color='0.75',lw=0.7,zorder=0)
ax.text(2,0.62,'2 bars ',fontsize=6.5,color='0.4',ha='right'); ax.text(4,0.62,' 4 bars',fontsize=6.5,color='0.4')
x=np.array([0.5,16]); ax.loglog(x,1.6*(x/0.5)**0.5,':',color='0.5',lw=0.7); ax.loglog(x,0.55*(x/0.5)**1.0,':',color='0.5',lw=0.7)
ax.text(16,1.6*32**0.5,r' $\alpha$=0.5',fontsize=6.5,color='0.4',va='center'); ax.text(16,0.55*32,r' $\alpha$=1',fontsize=6.5,color='0.4',va='center')
ax.set_xlabel('DFA window (bars)'); ax.set_ylabel('F(n) / F(0.5 bar), median over pieces'); ax.set_xlim(0.4,30)
ax.set_ylim(0.5,30); ax.legend(frameon=False,fontsize=6.5,loc='upper left'); fig.tight_layout(); fig.savefig('fig_fluct.pdf'); fig.savefig('fig_fluct.png',dpi=200)
# Fig 2: timing std vs input-fixed share (ICC bar), hi-hat, 44 pieces
a=pd.read_csv(U+'drumdfa/results/alpha_all.csv'); a=a[a.voice=='hihat_ride']
r=pd.read_csv(U+'drumdfa/results/repeat_multi_all.csv'); r=r[r.voice=='hihat_ride']
names={'amt_music-medium-800k':'AMT','groovae':'GrooVAE $\\tau$=1.0','groovae_t05':'GrooVAE $\\tau$=0.5','groovae_t15':'GrooVAE $\\tau$=1.5',
 'mgt_light_quantized_mc':'MGT (MC-dropout)','pink08':'1/f humanizer','white':'White humanizer','shuffled':'Shuffled human'}
fig,ax=plt.subplots(figsize=(3.3,2.3)); rows=[]
for m,lab in names.items():
    s=a[a.method==m].std_ms.median(); ic=r[r.method==m].icc_bar.median(); rows.append((m,s,ic))
    gen=not m in('pink08','white','shuffled')
    ax.scatter(s,ic,s=22,color='C0' if gen else '0.6',zorder=3)
    dx,dy,ha=(0.5,0.0,'left')
    if m=='groovae_t05': dy=0.05
    if m=='groovae_t15': dy=-0.05
    if m=='amt_music-medium-800k': dx,dy,ha=(-0.6,0.0,'right')
    if gen: ax.text(s+dx,ic+dy,lab,fontsize=6.5,ha=ha,va='center')
ax.text(22.6,0.12,'noise baselines\n(white, 1/f, shuffled)',fontsize=6.5,ha='center',va='bottom',color='0.4'); hs=a[a.method=='human'].std_ms.median(); ax.axvline(hs,color='k',ls='--',lw=0.8)
ax.text(hs,1.02,'human %.1f ms'%hs,fontsize=6.5,ha='center',va='bottom')
ax.set_xlim(0,25); ax.set_ylim(-0.08,1.0); ax.set_xlabel('Timing std, hi-hat (ms)'); ax.set_ylabel('Input-fixed share of drift (ICC)')
fig.tight_layout(); fig.savefig('fig_repeat.pdf'); fig.savefig('fig_repeat.png',dpi=200)
print(rows, hs)

"""Paper statistics computed from drumdfa result CSVs (no MIDI needed): cluster bootstrap, Holm, leave-one-drummer-out, scale-split sensitivity.
Usage: python paper_stats.py <full alpha_all.csv> <full dfa_curves.csv> <heldout alpha_all.csv> <out dir>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng = np.random.default_rng(0)
FULL, CURVES, HELD, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
drummer = lambda ids: ids.str.extract(r'^(drummer\d+)')[0]
MEAS = ['std_ms', 'alpha', 'alpha_short', 'alpha_long', 'psd_alpha_long']
B = 4000

def cluster_ci(d, grp):
    """median paired diff with 95% CI from a bootstrap that resamples drummers (clusters), then pieces within them."""
    d = np.asarray(d); grp = np.asarray(grp); u = np.unique(grp)
    idx = {g: np.where(grp == g)[0] for g in u}
    meds = np.empty(B)
    for b in range(B):
        gs = rng.choice(u, len(u), replace=True)
        sel = np.concatenate([rng.choice(idx[g], len(idx[g]), replace=True) for g in gs])
        meds[b] = np.median(d[sel])
    return np.median(d), np.percentile(meds, 2.5), np.percentile(meds, 97.5)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = adj; return out

def paired(df, m, voice, col, ref='human'):
    g = df[df.voice == voice]
    a = g[g.method == m].groupby('id')[col].first(); h = g[g.method == ref].groupby('id')[col].first()
    both = pd.concat([a.rename('m'), h.rename('h')], axis=1).dropna()
    return both

lines = []
# 1. drummer-cluster bootstrap + raw and Holm p, family = 3 AMT models x 3 voices x 5 measures (45 tests),
#    plus the largest Wilcoxon p with any one drummer left out
full = pd.read_csv(FULL)
rows = []
for m in ['amt_music-medium-800k', 'amt_music-small-800k', 'amt_music-large-800k', 'pink08', 'white']:
    for v in ['hihat_ride', 'kick', 'snare']:
        for c in MEAS:
            both = paired(full, m, v, c)
            if len(both) < 6: continue
            d = both.m - both.h; grp = drummer(both.index.to_series()).values
            med, lo, hi = cluster_ci(d.values, grp)
            per_dr = d.groupby(grp).median(); n_dr = len(per_dr); same = int((np.sign(per_dr) == np.sign(med)).sum())
            p_lodo = max((wilcoxon(both.m[grp != g], both.h[grp != g]).pvalue for g in np.unique(grp)
                          if (grp != g).sum() >= 6), default=np.nan)
            rows.append(dict(method=m, voice=v, measure=c, n_pairs=len(both), n_drummers=n_dr, drummers_same_sign=same,
                             human=both.h.median(), model=both.m.median(), diff=med, ci_lo=lo, ci_hi=hi,
                             p_raw=wilcoxon(both.m, both.h).pvalue, p_lodo_max=p_lodo))
st = pd.DataFrame(rows)
fam = st.method.str.startswith('amt')
st.loc[fam, 'p_holm'] = holm(st.loc[fam, 'p_raw'].values)
st.to_csv(f'{OUT}/cluster_bootstrap.csv', index=False)
lines += ['1. Paired differences vs human, full set. CI: bootstrap over drummers (clusters) then pieces.',
          '   Holm family: AMT medium + small + large x 3 voices x 5 measures (45 tests).',
          '   p_lodo: largest raw p with any one drummer left out. Robust: p_holm < 0.05, CI excludes 0, p_lodo < 0.05.', '']
show = st[st.method.str.startswith('amt')].copy()
for _, r in show.iterrows():
    lines.append(f"{r.method[4:-5]:<14}{r.voice:<11}{r.measure:<15} n={r.n_pairs:<4} dr={r.n_drummers} same={r.drummers_same_sign}  "
                 f"{r.human:.2f} vs {r.model:.2f}  diff {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  p_raw {r.p_raw:.1e}  p_holm {r.p_holm:.1e}  p_lodo {r.p_lodo_max:.1e}")
lines.append('')

# 2. scale-split sensitivity from F(n) curves (hi-hat, kick, snare; plain)
cur = pd.read_csv(CURVES); cur = cur[cur['mode'] == 'plain']
cols = [c for c in cur.columns if c.startswith('F_')]; bars = np.array([float(c[2:-4]) for c in cols])
def slope(F, lo, hi):
    ok = (bars >= lo) & (bars <= hi) & np.isfinite(F) & (F > 0)
    return np.polyfit(np.log10(bars[ok]), np.log10(F[ok]), 1)[0] if ok.sum() >= 3 else np.nan
srows = []
for _, r in cur.iterrows():
    F = r[cols].values.astype(float)
    for b in (1, 2, 4, 8):
        srows.append(dict(method=r.method, id=r.id, voice=r.voice, split=b, below=slope(F, 0.5, b), above=slope(F, b, 16)))
    for lo, hi in [(0.5, 1), (1, 2), (2, 4), (4, 8), (8, 16)]:
        srows.append(dict(method=r.method, id=r.id, voice=r.voice, split=f'{lo}-{hi}', band=slope(F, lo, hi)))
sl = pd.DataFrame(srows); sl.to_csv(f'{OUT}/scale_slopes.csv', index=False)
lines += ['2. Scale-split sensitivity (slopes of median-free per-piece F(n) from dfa_curves; windows 0.5 to 16 bars).',
          '   AMT medium minus human, median paired diff [drummer-cluster 95% CI]', '']
for v in ['hihat_ride', 'kick', 'snare']:
    for b in (1, 2, 4, 8):
        for side in ('below', 'above'):
            g = sl[(sl.voice == v) & (sl.split == b)]
            a = g[g.method == 'amt_music-medium-800k'].set_index('id')[side]; h = g[g.method == 'human'].set_index('id')[side]
            both = pd.concat([a.rename('m'), h.rename('h')], axis=1).dropna()
            if len(both) < 6: continue
            med, lo, hi = cluster_ci((both.m - both.h).values, drummer(both.index.to_series()).values)
            lines.append(f"{v:<11} split {b:>2} bars {side:<6} human {both.h.median():.2f} AMT {both.m.median():.2f}  diff {med:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(both)}")
    for band in ['0.5-1', '1-2', '2-4', '4-8', '8-16']:
        g = sl[(sl.voice == v) & (sl.split == band)]
        a = g[g.method == 'amt_music-medium-800k'].set_index('id')['band']; h = g[g.method == 'human'].set_index('id')['band']
        both = pd.concat([a.rename('m'), h.rename('h')], axis=1).dropna()
        if len(both) < 6: continue
        med, lo, hi = cluster_ci((both.m - both.h).values, drummer(both.index.to_series()).values)
        lines.append(f"{v:<11} local slope {band:>6} bars  human {both.h.median():.2f} AMT {both.m.median():.2f}  diff {med:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(both)}")
    lines.append('')

# 3. Table 3 cells for AMT small
lines.append('3. Table 3 cells (full set): n and medians')
for m in ['human', 'amt_music-medium-800k', 'amt_music-small-800k', 'amt_music-large-800k']:
    for v in ['hihat_ride', 'kick', 'snare']:
        g = full[(full.method == m) & (full.voice == v)]
        lines.append(f"{m:<24}{v:<11} n_alpha={g.alpha.notna().sum():<4} alpha={g.alpha.median():.2f} short={g.alpha_short.median():.2f} long={g.alpha_long.median():.2f} std={g.std_ms.median():.1f}")
lines.append('')

# 4. quantized prompt vs human prompt, same pieces
lines.append('4. Quantized-prompt AMT vs human-prompt AMT on the same pieces (paired)')
for v in ['hihat_ride', 'kick', 'snare']:
    for c in ['std_ms', 'alpha_short', 'alpha_long']:
        both = paired(full, 'amt_music-medium-800k_qprompt', v, c, ref='amt_music-medium-800k')
        if len(both) < 6: lines.append(f"{v:<11}{c:<13} n={len(both)} (too few)"); continue
        med, lo, hi = cluster_ci((both.m - both.h).values, drummer(both.index.to_series()).values)
        lines.append(f"{v:<11}{c:<13} n={len(both):<3} human-prompt {both.h.median():.2f} quant-prompt {both.m.median():.2f} diff {med:+.2f} [{lo:+.2f}, {hi:+.2f}] p={wilcoxon(both.m, both.h).pvalue:.1e}")
qp = full[full.method == 'amt_music-medium-800k_qprompt']
lines.append(f"qprompt files analysed: {qp.id.nunique()} pieces; hi-hat std_ms median {qp[qp.voice=='hihat_ride'].std_ms.median():.2f} ms "
             f"(10 ms grid alone gives 10/sqrt(12) = {10/np.sqrt(12):.2f} ms)")
lines.append('')

# 5. pattern-explained share of timing variance (proxy for a human repeat reference), held-out set
held = pd.read_csv(HELD)
lines.append('5. Share of timing variance explained by the pattern sequence: 1 - (detr_std/std)^2, median over pieces (held-out set)')
for v in ['hihat_ride', 'kick', 'snare']:
    for m in ['human', 'groovae', 'mgt_light_human', 'amt_music-medium-800k', 'white']:
        g = held[(held.method == m) & (held.voice == v)].dropna(subset=['std_ms', 'detr_std_ms'])
        sh = 1 - (g.detr_std_ms / g.std_ms) ** 2
        lines.append(f"{v:<11}{m:<24} n={len(g):<3} share={sh.median():.2f}")
for v in ['hihat_ride']:
    g = full[(full.method == 'human') & (full.voice == v)].dropna(subset=['std_ms', 'detr_std_ms'])
    lines.append(f"(full set) human {v} n={len(g)} share={(1 - (g.detr_std_ms / g.std_ms) ** 2).median():.2f}")
txt = '\n'.join(lines)
open(f'{OUT}/paper_stats.txt', 'w').write(txt); print(txt)

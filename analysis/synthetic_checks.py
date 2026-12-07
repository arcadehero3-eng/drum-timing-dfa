"""Synthetic checks of the measures (fGn calibration, detrending, rounding). Usage: python synthetic_checks.py <folder with dfa_lib.py> <out dir>
Usage: python synthetic_checks.py <folder with dfa_lib.py> <out dir>"""
import sys, os, numpy as np
sys.path.insert(0, sys.argv[1]); OUT = sys.argv[2]
from dfa_lib import dfa, dfa_range, fgn, _stats
rng = np.random.default_rng(1)
lines = []
per2 = 16   # 8th-note hi-hat: 16 onsets per 2 bars (median in data)
# (a) does removing the 32-position (2-bar) means bend F(s) at 2 bars?
n = 1200; scales = np.unique(np.floor(np.logspace(np.log10(4), np.log10(n // 4), 16)).astype(int))
for a in (0.5, 0.8, 1.0):
    raw, det = [], []
    for _ in range(200):
        x = fgn(n, a, rng); pos = np.arange(n) % per2
        y = x.copy()
        for p in range(per2): y[pos == p] -= y[pos == p].mean()
        raw.append(np.log10(dfa(x, scales)[2])); det.append(np.log10(dfa(y, scales)[2]))
    raw, det = np.median(raw, 0), np.median(det, 0); ls = np.log10(scales)
    loc = lambda F: np.diff(F) / np.diff(ls)
    lines.append(f"(a) alpha={a}: local slopes raw    " + " ".join(f"{s:.2f}" for s in loc(raw)))
    lines.append(f"    alpha={a}: local slopes detr.  " + " ".join(f"{s:.2f}" for s in loc(det)))
    lines.append(f"    window sizes (onsets; 16 = 2 bars): " + " ".join(str(s) for s in scales))
lines.append('')
# (b) number of window sizes in each fit for typical series
for n in (230, 410, 880):
    s_short = np.unique(np.floor(np.logspace(np.log10(4), np.log10(per2), 8)).astype(int))
    s_long = np.unique(np.floor(np.logspace(np.log10(2 * per2), np.log10(n // 4), 8)).astype(int))
    lines.append(f"(b) n={n}: alpha_short windows {list(s_short)} ({len(s_short)}); alpha_long windows {list(s_long)} ({len(s_long)})")
lines.append('')
# (c) 10 ms time grid (AMT resolution): round onset times to 10 ms and re-estimate
for n in (410, 880):
    for a in (0.5, 0.8, 1.0):
        r0, r1 = [], []
        for _ in range(200):
            dev = fgn(n, a, rng) * 15.0                       # ms, human-sized
            t = np.arange(n) * 125.0 + dev + rng.uniform(0, 10)  # 8ths at 120 BPM, random grid offset
            q = np.round(t / 10.0) * 10.0 - np.arange(n) * 125.0
            r0.append(_stats(dev - dev.mean(), per2, "")); r1.append(_stats(q - q.mean(), per2, ""))
        f = lambda r, k: np.nanmedian([x[k] for x in r])
        lines.append(f"(c) n={n} alpha={a}: std {f(r0,'std_ms'):.1f}->{f(r1,'std_ms'):.1f} ms, alpha_short {f(r0,'alpha_short'):.2f}->{f(r1,'alpha_short'):.2f}, "
                     f"alpha_long {f(r0,'alpha_long'):.2f}->{f(r1,'alpha_long'):.2f}")
os.makedirs(OUT, exist_ok=True); txt = "\n".join(lines); open(f"{OUT}/synthetic_checks.txt", "w").write(txt); print(txt)

"""Does AMT's long-range excess survive removing a smooth local-tempo curve?

tempo_check.py removed a 16-bar moving average and looked at 2-8 bars. This script removes a smooth
cubic spline (knots every 16 bars) fitted to each deviation series, and re-fits the exponents over
4-16 bars and 4 bars-to-n/4, where the excess was found. A spline removes slow tempo wander without the
edge effects of a moving average. If AMT's excess over the human disappears after the spline, it is slow
tempo drift that the metronome prevented in the humans; if it stays, it is faster than 16 bars.

Per piece, voice and method (same time window as evaluate.py, AMT prompt skipped):
  alpha_short, alpha_long, alpha_4to16           deviations from the global grid (as evaluate.py)
  alpha_short_sp, alpha_long_sp, alpha_4to16_sp  the same after subtracting the spline
  drift_share                                    share of variance taken out by the spline

Usage (in drumdfa_full, venv active):
    set DRUMDFA_MAX_T=300
    python spline_check.py         -> results/spline_all.csv, results/spline_summary.txt
"""
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline
from scipy.stats import wilcoxon

from dfa_lib import MIN_EVENTS, VOICES, deviations, dfa_range, drum_notes, fit_grid, onsets
from evaluate import AMT_PROMPT_S, MAX_T

warnings.filterwarnings("ignore", category=RuntimeWarning)
KNOT_STEPS = 16 * 16   # one knot every 16 bars of 16ths
METHODS = ("human", "amt", "pink08", "white", "shuffled", "iaaft", "twofgn")
N_BOOT = 4000


def spline_residual(k, d):
    k, idx = np.unique(k, return_index=True)
    d = d[idx]
    knots = np.arange(k[0] + KNOT_STEPS, k[-1] - KNOT_STEPS / 2, KNOT_STEPS)
    if len(knots) == 0:
        return d, d - np.polyval(np.polyfit(k, d, 1), k)
    return d, d - LSQUnivariateSpline(k, d, knots, k=3)(k)


def exponents(d, per2, suffix):
    return {f"alpha_short{suffix}": dfa_range(d, 4, per2),
            f"alpha_long{suffix}": dfa_range(d, 2 * per2, len(d) // 4),
            f"alpha_4to16{suffix}": dfa_range(d, 2 * per2, min(8 * per2, len(d) // 4))}


def analyse(path, bpm, t_min, t_max):
    notes = [n for n in drum_notes(path) if t_min <= n[0] < t_max]
    rows = []
    for voice, pitches in VOICES.items():
        t = onsets(notes, pitches)
        if len(t) < MIN_EVENTS:
            continue
        step, phase = fit_grid(t, bpm)
        d, k = deviations(t, step, phase, remove_pattern=True, return_k=True)
        if len(d) < MIN_EVENTS or d.std() < 1.0:
            continue
        o = np.argsort(k, kind="stable")
        d, k = d[o], k[o]
        per_bar = len(d) / max(1e-9, (k[-1] - k[0]) / 16)
        per2 = max(4, int(round(2 * per_bar)))
        d, res = spline_residual(k, d)
        row = dict(voice=voice, n=len(d), std_ms=float(d.std()), drift_share=float(1 - res.var() / d.var()))
        row.update(exponents(d, per2, ""))
        row.update(exponents(res, per2, "_sp"))
        rows.append(row)
    return rows


def cluster_ci(diff, drummer, rng):
    groups = [diff[drummer == g] for g in np.unique(drummer)]
    meds = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        x = np.concatenate([rng.choice(groups[i], len(groups[i])) for i in pick])
        meds.append(np.median(x))
    return np.percentile(meds, [2.5, 97.5])


def main():
    man = pd.read_csv("inputs/manifest.csv").set_index("id")
    rows = []
    for mdir in sorted(glob.glob(os.path.join("outputs", "*", ""))):
        method = os.path.basename(os.path.normpath(mdir))
        if re.search(r"_s\d+$", method) or "qprompt" in method or not method.startswith(METHODS):
            continue
        is_amt = method.startswith("amt")
        files = sorted(glob.glob(os.path.join(mdir, "*.mid")))
        print(f"{method}: {len(files)} files", flush=True)
        for f in files:
            pid = os.path.splitext(os.path.basename(f))[0]
            if pid not in man.index:
                continue
            for x in analyse(f, man.loc[pid, "bpm"], AMT_PROMPT_S if is_amt else 0.0, MAX_T):
                rows.append(dict(method=method, id=pid, drummer=pid.split("_")[0], **x))
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/spline_all.csv", index=False)

    rng = np.random.default_rng(0)
    cols = ["drift_share", "alpha_short", "alpha_short_sp", "alpha_4to16", "alpha_4to16_sp",
            "alpha_long", "alpha_long_sp"]
    lines = [f"Spline check, knots every 16 bars, MAX_T = {MAX_T:g} s. Paired vs human; "
             "CI: drummer-cluster bootstrap of the median difference.", ""]
    for voice in VOICES:
        h = df[(df.method == "human") & (df.voice == voice)].set_index("id")
        lines.append(f"{voice}  human medians: " + "  ".join(f"{c} {h[c].median():.2f}" for c in cols))
        for m in sorted(df.method.unique()):
            if m == "human":
                continue
            g = df[(df.method == m) & (df.voice == voice)].set_index("id")
            for c in cols:
                j = pd.concat([h[c], g[c], h["drummer"]], axis=1, keys=["h", "g", "dr"]).dropna()
                if len(j) < 10:
                    continue
                diff = (j.g - j.h).to_numpy()
                lo, hi = cluster_ci(diff, j.dr.to_numpy(), rng)
                p = wilcoxon(j.g, j.h).pvalue
                lines.append(f"  {m:24s} {c:15s} n={len(j):3d}  {j.h.median():.2f} vs {j.g.median():.2f}  "
                             f"diff {np.median(diff):+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.1e}")
        lines.append("")
    txt = "\n".join(lines)
    open("results/spline_summary.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

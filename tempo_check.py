"""Tempo-drift control: is a model's high alpha beyond 2 bars just slow tempo drift?

GMD drummers played to a metronome, which keeps their slow drift bounded. A free-running model such as
AMT has no click, so any slow tempo wander shows up as long-range correlated deviations from the one
constant-tempo grid that evaluate.py fits. This script measures that drift and re-runs DFA with it removed.

Per piece, voice and method (same time window as evaluate.py, AMT prompt skipped):
  tempo_cv_pct     variation of local tempo between 8-bar blocks (std / mean of the fitted 16th step, %)
  drift_sd_ms      std of the 8-bar block means of the deviations (size of the slow component, ms)
  alpha_2to8       DFA exponent over 2 to 8 bars, deviations from the global grid (as evaluate.py)
  alpha_2to8_dt    the same after subtracting a 16-bar moving average (local tempo removed)
Both alphas use the same 2-to-8-bar range, so they can be compared directly. If AMT's excess over the
human disappears in alpha_2to8_dt, its long-range structure is tempo drift; if it stays, it is not.

Usage (in drumdfa_full, venv active):
    set DRUMDFA_MAX_T=300
    python tempo_check.py          -> results/tempo_all.csv, results/tempo_summary.txt
"""
import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from dfa_lib import MIN_EVENTS, PATTERN_PERIOD, VOICES, deviations, dfa_range, drum_notes, fit_grid, onsets
from evaluate import AMT_PROMPT_S, MAX_T

warnings.filterwarnings("ignore", category=RuntimeWarning)

BLOCK_STEPS = 8 * 16      # 8 bars of 16ths: block for local tempo
SMOOTH_STEPS = 16 * 16    # 16-bar moving average: what "local tempo" removes
METHODS = ("human", "amt", "pink08", "white", "shuffled")


def moving_mean(k, d, width):
    """Mean of d over notes with |k_j - k_i| <= width / 2, for each note i (k sorted)."""
    c = np.concatenate([[0.0], np.cumsum(d)])
    lo = np.searchsorted(k, k - width // 2, side="left")
    hi = np.searchsorted(k, k + width // 2, side="right")
    return (c[hi] - c[lo]) / np.maximum(1, hi - lo)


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
        order = np.argsort(k)
        d, k = d[order], k[order]
        per_bar = len(d) / max(1e-9, (k[-1] - k[0]) / 16)
        per2 = max(4, int(round(2 * per_bar)))
        # local tempo per 8-bar block: slope of onset time against grid index
        tk = phase + k * step + d / 1000.0
        blocks = k // BLOCK_STEPS
        steps, means = [], []
        for b in np.unique(blocks):
            m = blocks == b
            if m.sum() >= 16 and np.ptp(k[m]) > BLOCK_STEPS / 2:
                steps.append(np.polyfit(k[m], tk[m], 1)[0])
                means.append(d[m].mean())
        d_dt = d - moving_mean(k, d, SMOOTH_STEPS)
        pos = (k % PATTERN_PERIOD).astype(int)
        for p in np.unique(pos):
            d_dt[pos == p] -= d_dt[pos == p].mean()
        hi = min(4 * per2, len(d) // 4)
        rows.append(dict(voice=voice, n=len(d),
                         tempo_cv_pct=100 * np.std(steps) / np.mean(steps) if len(steps) >= 3 else np.nan,
                         drift_sd_ms=float(np.std(means)) if len(means) >= 3 else np.nan,
                         alpha_2to8=dfa_range(d, per2, hi, n_scales=6),
                         alpha_2to8_dt=dfa_range(d_dt, per2, hi, n_scales=6)))
    return rows


def main():
    man = pd.read_csv(os.path.join("inputs", "manifest.csv")).set_index("id")
    rows = []
    for d in sorted(glob.glob(os.path.join("outputs", "*", ""))):
        method = os.path.basename(os.path.normpath(d))
        if not method.startswith(METHODS) or method[-3:-1] == "_s":
            continue
        amt = method.startswith("amt")
        files = sorted(glob.glob(os.path.join(d, "*.mid")))
        print(f"{method}: {len(files)} files")
        for f in files:
            pid = os.path.splitext(os.path.basename(f))[0]
            if pid not in man.index:
                continue
            for r in analyse(f, man.loc[pid, "bpm"], AMT_PROMPT_S if amt else 0.0, MAX_T):
                rows.append(dict(method=method, id=pid, **r))
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(os.path.join("results", "tempo_all.csv"), index=False)
    cols = ["tempo_cv_pct", "drift_sd_ms", "alpha_2to8", "alpha_2to8_dt"]
    lines = [f"Tempo-drift control (0 to {MAX_T:.0f} s; AMT from {AMT_PROMPT_S:.0f} s). Medians; p = paired Wilcoxon vs human.", ""]
    for voice, g in df.groupby("voice"):
        lines.append(f"== {voice} ==")
        lines.append(f"{'method':<24}{'pieces':>7}" + "".join(f"{c:>15}{'p':>10}" for c in cols))
        hum = g[g.method == "human"].set_index("id")
        for m in ["human"] + sorted(x for x in g.method.unique() if x != "human"):
            gm = g[g.method == m].set_index("id")
            line = f"{m:<24}{len(gm):>7}"
            for c in cols:
                both = pd.concat([gm[c].rename("m"), hum[c].rename("h")], axis=1).dropna()
                p = wilcoxon(both.m, both.h).pvalue if (m != "human" and len(both) >= 6) else np.nan
                line += f"{gm[c].median():>15.3f}{p:>10.1e}"
            lines.append(line)
        lines.append("")
    txt = "\n".join(lines)
    with open(os.path.join("results", "tempo_summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

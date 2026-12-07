"""Multi-seed repeat test: what share of a model's timing is fixed by its input?

Needs at least 3 runs of a method: the base folder outputs/<method> (run 1) plus outputs/<method>_s2,
outputs/<method>_s3, ... (runs 2, 3, ...). For every piece and drum voice it computes:

  r_step_pairs  mean Pearson r of per-note timing over all pairs of runs (grid steps both runs play)
  r_bar_pairs   mean Pearson r of bar-level drift over all pairs of runs. Each run's bar mean uses ALL its
                notes in that bar, so this does not depend on the runs sharing hits.
  icc_step      ICC(1) of per-note timing over the steps that ALL runs play
                = share of timing variance fixed by the input (0 = all generated, 1 = all inherited)
  icc_bar       ICC(1) of bar-level drift over bars all runs share
  shared_all    share of steps that all runs play (low for free-running models such as AMT)

Usage (from the drumdfa folder, after the extra seed runs):
    python repeat_multi.py            -> results/repeat_multi_all.csv, results/repeat_multi_summary.txt
"""
import glob
import itertools
import os
import re
import warnings

import numpy as np
import pandas as pd

from dfa_lib import VOICES
from evaluate import AMT_PROMPT_S, MAX_T
from repeat_test import MIN_COMMON_BARS, MIN_COMMON_STEPS, corr, timing_by_step

warnings.filterwarnings("ignore", category=RuntimeWarning)  # empty-slice means on short voices

MIN_RUNS = 3
BAR_STEPS = 16


def icc1(x):
    """One-way random-effects ICC(1) for an (items x runs) matrix."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    if n < 3 or k < 2:
        return np.nan
    row_mean = x.mean(axis=1)
    msb = k * ((row_mean - x.mean()) ** 2).sum() / (n - 1)
    msw = ((x - row_mean[:, None]) ** 2).sum() / (n * (k - 1))
    den = msb + (k - 1) * msw
    return float((msb - msw) / den) if den > 1e-12 else np.nan


def find_methods():
    """{method: [run folders in order]} for every method with at least MIN_RUNS runs."""
    out = {}
    for d in sorted(glob.glob(os.path.join("outputs", "*", ""))):
        name = os.path.basename(os.path.normpath(d))
        if re.search(r"_s\d+$", name):
            continue
        runs = [d]
        for i in range(2, 10):
            di = os.path.join("outputs", f"{name}_s{i}", "")
            if os.path.isdir(di):
                runs.append(di)
        if len(runs) >= MIN_RUNS:
            out[name] = runs
    return out


def main():
    man = pd.read_csv(os.path.join("inputs", "manifest.csv")).set_index("id")
    methods = find_methods()
    if not methods:
        print(f"no method has {MIN_RUNS} or more runs (outputs/<method>, <method>_s2, <method>_s3 ...)")
        return
    rows = []
    for m, runs in methods.items():
        amt = m.startswith("amt")
        print(f"{m}: {len(runs)} runs")
        for f1 in sorted(glob.glob(os.path.join(runs[0], "*.mid"))):
            pid = os.path.splitext(os.path.basename(f1))[0]
            files = [os.path.join(d, pid + ".mid") for d in runs]
            if pid not in man.index or not all(os.path.exists(f) for f in files):
                continue
            r = man.loc[pid]
            grid = None if amt else (r.step_s, r.phase_s)
            t_min = AMT_PROMPT_S if amt else 0.0
            for voice, pitches in VOICES.items():
                series = [timing_by_step(f, r.bpm, grid, t_min, MAX_T, pitches) for f in files]
                series = [s for s in series if s]
                row = dict(method=m, id=pid, voice=voice, runs=len(series))
                if len(series) < MIN_RUNS:
                    rows.append(row)
                    continue
                bars = [pd.Series(s).groupby(lambda k: k // BAR_STEPS).mean() for s in series]
                rs, rb = [], []
                for a, b in itertools.combinations(range(len(series)), 2):
                    common = sorted(set(series[a]) & set(series[b]))
                    if len(common) >= MIN_COMMON_STEPS:
                        rs.append(corr([series[a][k] for k in common], [series[b][k] for k in common]))
                    cb = bars[a].index.intersection(bars[b].index)
                    if len(cb) >= MIN_COMMON_BARS:
                        rb.append(corr(bars[a][cb].values, bars[b][cb].values))
                row["r_step_pairs"] = float(np.nanmean(rs)) if rs else np.nan
                row["r_bar_pairs"] = float(np.nanmean(rb)) if rb else np.nan
                common_all = sorted(set.intersection(*[set(s) for s in series]))
                row["shared_all"] = len(common_all) / max(1, min(len(s) for s in series))
                row["icc_step"] = icc1([[s[k] for s in series] for k in common_all]) \
                    if len(common_all) >= MIN_COMMON_STEPS else np.nan
                bars_all = bars[0].index
                for b in bars[1:]:
                    bars_all = bars_all.intersection(b.index)
                row["icc_bar"] = icc1(np.column_stack([b[bars_all].values for b in bars])) \
                    if len(bars_all) >= MIN_COMMON_BARS else np.nan
                rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(os.path.join("results", "repeat_multi_all.csv"), index=False)
    summ = df.groupby(["voice", "method"]).agg(
        runs=("runs", "max"),
        pieces=("r_bar_pairs", lambda x: int(x.notna().sum())),
        shared_all=("shared_all", "median"),
        r_step=("r_step_pairs", "median"),
        r_bar=("r_bar_pairs", "median"),
        icc_step=("icc_step", "median"),
        icc_step_n=("icc_step", lambda x: int(x.notna().sum())),
        icc_bar=("icc_bar", "median")).round(3)
    txt = (f"Multi-seed repeat test (time window {AMT_PROMPT_S:.0f} s for AMT / 0 s others to {MAX_T:.0f} s)\n"
           "medians over pieces; r = mean over run pairs; icc = share of timing variance fixed by the input\n"
           "~0 = generated afresh each run, ~1 = dictated by the input\n\n" + summ.to_string())
    with open(os.path.join("results", "repeat_multi_summary.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

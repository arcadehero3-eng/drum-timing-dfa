"""Final step: DFA on every method's outputs, paired against the human performances.

Reads outputs/<method>/<id>.mid for every method folder, with bpm and grid from inputs/manifest.csv.

Two analyses per voice:
  plain   deviations with the mean of each 2-bar grid position removed (swing / fixed 2-bar pattern)
  detr    pattern-aware detrending: the mean timing of each (repeated pattern, position) removed, so that
          timing jumps caused by switching patterns between song sections do not count as drift.
          Patterns come from the shared quantized input (same windows for every method). For free-running
          models (folders starting with amt_) the output's own pattern is used.

Writes:
  results/alpha_all.csv        one row per method x piece x voice
  results/summary.txt          paired tables (all pieces, and pieces where >=80% of 2-bar windows repeat)
  results/alpha_by_method.png  boxplots of alpha within / beyond 2 bars, plain and detrended
  results/dfa_curves.png       median F(n) curves per method, window size in bars, line at 2 bars
  results/dfa_curves.csv       the curve values

All methods are cut to the first MAX_T = 90 s; for amt_* the first 8 s (the human prompt) are skipped.
psd_alpha_long: spectral exponent at time scales beyond 2 bars, converted to the DFA scale.

Usage: python evaluate.py [--voices hihat_ride,kick,snare]
"""
import argparse
import glob
import re
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from dfa_lib import CURVE_BARS, analyse_midi, drum_notes

# every method (and the human) is cut to the first MAX_T s. Default 90 s (AMT's default generation length).
# For the long runs set it in the Anaconda prompt first:  set DRUMDFA_MAX_T=300
MAX_T = float(os.environ.get("DRUMDFA_MAX_T", "90"))
# results folder; set DRUMDFA_OUT=results_300s to keep the 90 s results untouched
OUT = os.environ.get("DRUMDFA_OUT", "results")
AMT_PROMPT_S = 8.0   # AMT output files start with this many seconds of the human prompt: skipped
CONSTANT_SHARE = 0.8  # "constant-pattern" pieces: at least this share of 2-bar windows are repeats


def collect(man):
    rows, curves = [], []
    refs = {pid: (drum_notes(r.quantized_midi), r.step_s, r.phase_s) for pid, r in man.iterrows()}
    for method_dir in sorted(glob.glob(os.path.join("outputs", "*", ""))):
        method = os.path.basename(os.path.normpath(method_dir))
        if re.search(r"_s\d+$", method):
            continue  # repeat runs (_s2, _s3, ...) are only used by repeat_test.py and repeat_multi.py
        own_pattern = method.startswith("amt")
        files = sorted(glob.glob(os.path.join(method_dir, "*.mid")))
        print(f"{method}: {len(files)} files")
        for f in files:
            pid = os.path.splitext(os.path.basename(f))[0]
            if pid not in man.index:
                continue
            res, cur = analyse_midi(f, man.loc[pid, "bpm"], return_curves=True,
                                    pattern_ref=None if own_pattern else refs[pid],
                                    t_min=AMT_PROMPT_S if own_pattern else 0.0, t_max=MAX_T)
            rows += [dict(method=method, id=pid, **x) for x in res]
            curves += [dict(method=method, id=pid, voice=c["voice"], mode=c["mode"],
                            **{f"F_{b:g}bars": v for b, v in zip(CURVE_BARS, c["F"])}) for c in cur]
    return pd.DataFrame(rows), pd.DataFrame(curves)


def table(df, col, std_col):
    lines = []
    for voice, g in df.groupby("voice"):
        lines.append(f"== {voice} ==")
        hum = g[g.method == "human"].set_index("id")[col]
        lines.append(f"{'method':<24}{'pieces':>7}{'median alpha':>14}{'median std ms':>15}{'diff vs human':>15}{'Wilcoxon p':>12}")
        methods = ["human"] + sorted(m for m in g.method.unique() if m != "human")
        for m in methods:
            gm = g[g.method == m]
            a = gm.set_index("id")[col]
            both = pd.concat([a, hum], axis=1, keys=["m", "h"]).dropna()
            diff = (both.m - both.h).median() if len(both) else np.nan
            p = wilcoxon(both.m, both.h).pvalue if (m != "human" and len(both) >= 6) else np.nan
            lines.append(f"{m:<24}{a.notna().sum():>7}{a.median():>14.3f}{gm[std_col].median():>15.2f}{diff:>15.3f}{p:>12.2e}")
        lines.append("")
    return lines


def plot_boxes(df, path):
    import matplotlib.pyplot as plt
    voices = sorted(df.voice.unique())
    cols = [("alpha_short", "plain, within 2 bars"), ("alpha_long", "plain, beyond 2 bars"),
            ("detr_alpha_short", "pattern-detrended, within 2 bars"),
            ("detr_alpha_long", "pattern-detrended, beyond 2 bars")]
    methods = ["human"] + sorted(m for m in df.method.unique() if m != "human")
    fig, axes = plt.subplots(len(cols), len(voices), figsize=(5 * len(voices), 4.2 * len(cols)),
                             sharey=True, squeeze=False)
    for i, (col, title) in enumerate(cols):
        for j, v in enumerate(voices):
            ax = axes[i, j]
            g = df[(df.voice == v) & df[col].notna()]
            ax.boxplot([g[g.method == m][col] for m in methods], tick_labels=methods)
            ax.axhline(0.5, color="k", lw=0.8, ls="--")
            ax.set_title(f"{v}: {title}", fontsize=10)
            ax.tick_params(axis="x", rotation=60, labelsize=8)
        axes[i, 0].set_ylabel("DFA alpha")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_curves(cv, path):
    import matplotlib.pyplot as plt
    fcols = [c for c in cv.columns if c.startswith("F_")]
    voices = sorted(cv.voice.unique())
    modes = ["plain", "detr"]
    methods = ["human"] + sorted(m for m in cv.method.unique() if m not in ("human", "quantized"))
    fig, axes = plt.subplots(len(modes), len(voices), figsize=(5.5 * len(voices), 4.5 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        for j, v in enumerate(voices):
            ax = axes[i, j]
            for m in methods:
                g = cv[(cv.voice == v) & (cv["mode"] == mode) & (cv.method == m)][fcols]
                med = g.median(skipna=True).values
                ok = ~np.isnan(med) & (g.notna().sum().values >= 5)
                if ok.sum() >= 2:
                    ax.loglog(CURVE_BARS[ok], med[ok], "o-" if m == "human" else ".-",
                              lw=2.5 if m == "human" else 1, label=m)
            ax.axvline(2, color="grey", lw=0.8, ls=":")
            x = np.array([0.5, 16])
            ax.loglog(x, 0.6 * (x / 2) ** 0.5, "k--", lw=0.6, label="slope 0.5")
            ax.loglog(x, 0.6 * (x / 2) ** 1.0, "k:", lw=0.6, label="slope 1.0")
            ax.set(title=f"{v}: {'pattern-detrended' if mode == 'detr' else 'plain'}",
                   xlabel="window size (bars)", ylabel="F(n) / std (median over pieces)")
        axes[i, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default=None, help="comma list, default all")
    a = ap.parse_args()
    man = pd.read_csv(os.path.join("inputs", "manifest.csv")).set_index("id")
    os.makedirs(OUT, exist_ok=True)
    df, cv = collect(man)
    if a.voices:
        df = df[df.voice.isin(a.voices.split(","))]
        cv = cv[cv.voice.isin(a.voices.split(","))]
    df.to_csv(os.path.join(OUT, "alpha_all.csv"), index=False)
    cv.to_csv(os.path.join(OUT, "dfa_curves.csv"), index=False)

    # constant-pattern subset, judged on the human performance of each piece (same pieces for every method)
    hum = df[df.method == "human"].groupby("id").repeated_share.max()
    const_ids = set(hum[hum >= CONSTANT_SHARE].index)

    lines = []
    for col, std_col in [("alpha", "std_ms"), ("alpha_short", "std_ms"), ("alpha_long", "std_ms"),
                         ("psd_alpha_long", "std_ms"),
                         ("detr_alpha_short", "detr_std_ms"), ("detr_alpha_long", "detr_std_ms"),
                         ("detr_psd_alpha_long", "detr_std_ms")]:
        lines.append(f"######## {col}  (all pieces) ########")
        lines += table(df, col, std_col)
    lines.append(f"######## constant-pattern pieces only ({len(const_ids)} pieces with >= "
                 f"{CONSTANT_SHARE:.0%} repeated 2-bar windows) ########")
    sub = df[df.id.isin(const_ids)]
    for col, std_col in [("alpha_long", "std_ms"), ("detr_alpha_long", "detr_std_ms")]:
        lines.append(f"---- {col} ----")
        lines += table(sub, col, std_col)
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    plot_boxes(df, os.path.join(OUT, "alpha_by_method.png"))
    plot_curves(cv, os.path.join(OUT, "dfa_curves.png"))
    print(f"plots written to {OUT}/")


if __name__ == "__main__":
    main()

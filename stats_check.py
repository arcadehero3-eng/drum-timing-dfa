"""Statistics for the paper: bootstrap intervals and a check of the DFA/PSD estimators on synthetic noise.

Part 1 (bootstrap): from results/alpha_all.csv (written by evaluate.py), for every voice, method and measure:
  median with a 95% bootstrap interval, and the paired median difference against the human version of
  the same piece with its 95% interval. Holm-corrected Wilcoxon p over all tests in the table.
Part 2 (calibration): fractional Gaussian noise with known alpha (0.5 to 1.0) at the series lengths of
  the real data. Reports what alpha, alpha_short, alpha_long and psd_alpha_long read, median and 5-95%.

Usage (in drumdfa or drumdfa_full, venv active):
    python stats_check.py          -> results/stats_bootstrap.csv, results/stats_calibration.csv,
                                      results/stats_summary.txt
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from dfa_lib import _stats, fgn

warnings.filterwarnings("ignore", category=RuntimeWarning)

MEASURES = ["std_ms", "alpha", "alpha_short", "alpha_long", "psd_alpha_long", "detr_alpha_long"]
N_BOOT = 2000
SEED = 0


def boot_median(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 6:
        return np.nan, np.nan, np.nan
    b = np.median(rng.choice(x, (N_BOOT, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def bootstrap_part(rng):
    df = pd.read_csv(os.path.join("results", "alpha_all.csv"))
    rows = []
    for voice, g in df.groupby("voice"):
        hum = g[g.method == "human"].groupby("id")[MEASURES].first()
        for m in sorted(g.method.unique()):
            gm = g[g.method == m].groupby("id")[MEASURES].first()
            for c in MEASURES:
                med, lo, hi = boot_median(gm[c], rng)
                row = dict(voice=voice, method=m, measure=c, n=int(gm[c].notna().sum()), median=med, ci_lo=lo, ci_hi=hi)
                if m != "human":
                    both = pd.concat([gm[c].rename("m"), hum[c].rename("h")], axis=1).dropna()
                    d = (both.m - both.h).values
                    row["diff"], row["diff_lo"], row["diff_hi"] = boot_median(d, rng)
                    row["p"] = wilcoxon(both.m, both.h).pvalue if len(both) >= 6 else np.nan
                rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].values)
    return out


def calibration_part(rng):
    df = pd.read_csv(os.path.join("results", "alpha_all.csv"))
    hum = df[(df.method == "human") & df.n.notna()]
    lengths = [int(np.percentile(hum.n, q)) for q in (10, 50, 90)]
    per2 = int(np.median(hum.onsets_per_2bars))
    rows = []
    for n in lengths:
        for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            res = [_stats(fgn(n, a, rng) * 15.0, per2, "") for _ in range(200)]
            r = pd.DataFrame(res)
            for c in ["alpha", "alpha_short", "alpha_long", "psd_alpha_long"]:
                rows.append(dict(n=n, per2=per2, true_alpha=a, measure=c, median=r[c].median(),
                                 p05=r[c].quantile(0.05), p95=r[c].quantile(0.95)))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    b = bootstrap_part(rng)
    c = calibration_part(rng)
    os.makedirs("results", exist_ok=True)
    b.to_csv(os.path.join("results", "stats_bootstrap.csv"), index=False)
    c.to_csv(os.path.join("results", "stats_calibration.csv"), index=False)
    lines = ["Bootstrap (hi-hat/ride only here; all voices in stats_bootstrap.csv): median [95% CI], paired diff vs human [95% CI], Holm p", ""]
    hh = b[b.voice == "hihat_ride"]
    for c_ in MEASURES:
        lines.append(f"-- {c_} --")
        for _, r in hh[hh.measure == c_].iterrows():
            s = f"{r.method:<26} n={r.n:<4} {r['median']:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
            if r.method != "human" and not np.isnan(r.get("diff", np.nan)):
                s += f"   diff {r['diff']:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]  p_holm {r.p_holm:.1e}"
            lines.append(s)
        lines.append("")
    lines.append("Calibration on synthetic fGn (median and 5-95% of 200 series)")
    piv = c.assign(cell=c.apply(lambda r: f"{r['median']:.2f} ({r.p05:.2f}-{r.p95:.2f})", axis=1)) \
           .pivot_table(index=["n", "true_alpha"], columns="measure", values="cell", aggfunc="first")
    lines.append(piv.to_string())
    txt = "\n".join(lines)
    with open(os.path.join("results", "stats_summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

"""Shared tools: drum onsets from MIDI, microtiming deviations, grid fitting, DFA."""
import numpy as np
import pretty_midi

# GMD / Roland TD-11 pitch numbers (same mapping as Magenta GrooVAE)
VOICES = {
    "hihat_ride": {42, 44, 46, 22, 26, 51, 59, 53},
    "kick": {35, 36},
    "snare": {38, 40, 37},
}
MIN_EVENTS = 200
OFFGRID_MS = 60.0
PATTERN_PERIOD = 32  # grid steps; 32 sixteenths = 2 bars of 4/4  # onsets further than this from the grid are treated as off-grid (triplets, grace notes)


def drum_notes(midi_path):
    """All drum notes as (start_s, pitch, velocity). Takes drum tracks if flagged, otherwise every track."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    insts = [i for i in pm.instruments if i.is_drum] or pm.instruments
    return [(n.start, n.pitch, n.velocity) for i in insts for n in i.notes]


def onsets(notes, pitches, merge_s=0.03):
    t = np.sort(np.array([s for s, p, _ in notes if p in pitches]))
    if len(t) == 0:
        return t
    keep = [t[0]]
    for x in t[1:]:
        if x - keep[-1] > merge_s:
            keep.append(x)
    return np.array(keep)


def fit_grid(t, bpm, tempo_range=0.03, n_tempo=61, n_phase=60):
    """Find the 16th-note step and phase that best explain the onsets.

    Searches tempo within +-tempo_range of bpm and every phase. Minimizes the median absolute deviation.
    This handles files that do not start on beat 1 at t=0 and models that drift slightly in tempo.
    Returns (step_s, phase_s)."""
    best = (np.inf, 60.0 / bpm / 4.0, 0.0)
    for scale in np.linspace(1 - tempo_range, 1 + tempo_range, n_tempo):
        step = 60.0 / (bpm * scale) / 4.0
        phases = np.linspace(0, step, n_phase, endpoint=False)
        r = (t[None, :] - phases[:, None]) / step
        dev = np.abs(r - np.round(r)) * step
        cost = np.median(dev, axis=1)
        i = int(np.argmin(cost))
        if cost[i] < best[0]:
            best = (cost[i], step, phases[i])
    return best[1], best[2]


def deviations(t, step, phase=0.0, remove_pattern=True, period=PATTERN_PERIOD, return_k=False):
    """Deviation (ms) of each onset from the nearest grid point. Off-grid notes are dropped.
    If remove_pattern, subtract the mean deviation at each grid position within `period` steps
    (default 32 = 2 bars). This removes swing and any pattern that simply repeats every 2 bars,
    which deterministic 2-bar generators produce and which DFA would otherwise read as correlation."""
    k = np.round((t - phase) / step)
    d = (t - phase - k * step) * 1000.0
    ok = np.abs(d) < OFFGRID_MS
    d, k = d[ok], k[ok]
    if remove_pattern and len(d):
        pos = (k % period).astype(int)
        for p in np.unique(pos):
            d[pos == p] -= d[pos == p].mean()
    return (d, k.astype(int)) if return_k else d


def dfa(x, scales=None, order=1):
    """Detrended fluctuation analysis. Returns (alpha, scales, F)."""
    x = np.asarray(x, float)
    y = np.cumsum(x - x.mean())
    n = len(y)
    if scales is None:
        scales = np.unique(np.floor(np.logspace(np.log10(8), np.log10(n // 4), 14)).astype(int))
    F = []
    for s in scales:
        m = n // s
        segs = y[: m * s].reshape(m, s)
        tt = np.arange(s)
        coef = np.polynomial.polynomial.polyfit(tt, segs.T, order)
        fit = np.polynomial.polynomial.polyval(tt, coef)
        F.append(np.sqrt(np.mean((segs - fit) ** 2)))
    F = np.array(F)
    alpha = np.polyfit(np.log10(scales), np.log10(F), 1)[0]
    return alpha, scales, F


def dfa_range(x, lo, hi, n_scales=8):
    """DFA exponent fitted only over window sizes lo..hi (in onsets). NaN if the range is too narrow."""
    if hi < 1.5 * lo:
        return np.nan
    scales = np.unique(np.floor(np.logspace(np.log10(lo), np.log10(hi), n_scales)).astype(int))
    if len(scales) < 3:
        return np.nan
    return float(dfa(x, scales)[0])


CLASS_OF = {p: c for c, ps in {
    "kick": {35, 36}, "snare": {37, 38, 40}, "hh_closed": {42, 22, 44}, "hh_open": {46, 26},
    "tom_lo": {43, 58}, "tom_mid": {45, 47}, "tom_hi": {48, 50}, "crash": {49, 52, 55, 57},
    "ride": {51, 53, 59}}.items() for p in ps}
SIM_THRESHOLD = 0.6   # Jaccard similarity for two 2-bar windows to count as "the same pattern"
CURVE_BARS = np.array([0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16])  # window sizes for F(n) curves, in bars


PATTERN_CLASSES = {"kick", "snare", "hh_closed", "hh_open", "ride"}  # ghost toms/crashes ignored for pattern identity


def window_patterns(notes, step, phase, period=PATTERN_PERIOD):
    """Quantized pattern of every 2-bar window: set of (step-in-window, drum class)."""
    pats = {}
    for s, p, _ in notes:
        k = int(np.round((s - phase) / step))
        if k < 0 or CLASS_OF.get(p) not in PATTERN_CLASSES:
            continue
        pats.setdefault(k // period, set()).add((k % period, CLASS_OF[p]))
    return pats


def cluster_windows(pats, thr=SIM_THRESHOLD):
    """Greedy clustering of windows by Jaccard similarity of their patterns. Returns {window: cluster}."""
    reps, lab = [], {}
    for w in sorted(pats):
        p = pats[w]
        best, bj = None, thr
        for ci, rp in enumerate(reps):
            j = len(p & rp) / max(1, len(p | rp))
            if j >= bj:
                best, bj = ci, j
        if best is None:
            reps.append(p)
            best = len(reps) - 1
        lab[w] = best
    return lab


def pattern_detrend(d, w, pos, lab, min_repeats=2):
    """Subtract the mean deviation per (pattern cluster, position in window).

    This removes any timing that is a fixed function of the pattern being played, including the
    jumps when a deterministic model switches pattern between sections. What remains is timing
    that varies between repeats of the same pattern: drift and noise.
    Onsets in patterns that occur fewer than min_repeats times are dropped (nothing to compare with)."""
    c = np.array([lab.get(x, -1) for x in w])
    keep = np.zeros(len(d), bool)
    out = d.copy()
    for ci in np.unique(c):
        in_c = c == ci
        if ci < 0 or len(np.unique(w[in_c])) < min_repeats:
            continue
        for p in np.unique(pos[in_c]):
            m = in_c & (pos == p)
            if m.sum() >= min_repeats:
                out[m] -= d[m].mean()
                keep |= m
    return out[keep], keep


def psd_alpha(x, f_hi, f_lo=None, n_bins=10):
    """Spectral estimate of the DFA-equivalent exponent: P(f) ~ f^-beta, alpha = (beta + 1) / 2.

    Fitted only for frequencies f_lo..f_hi (cycles per onset); use f_hi = 1/(onsets per 2 bars) to look
    only at time scales longer than 2 bars. Periodogram averaged in log-spaced bins.
    Unlike DFA, this is not inflated by periodic components (Kawai et al. 2026)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f_lo = f_lo or 2.0 / n
    if f_hi <= 2 * f_lo:
        return np.nan
    f = np.fft.rfftfreq(n)[1:]
    p = (np.abs(np.fft.rfft(x)) ** 2)[1:]
    edges = np.logspace(np.log10(f_lo), np.log10(f_hi), n_bins + 1)
    # Snap every bin edge to halfway between two FFT frequencies (k + 0.5) / n. Otherwise an edge can land
    # exactly on a frequency, and tiny floating-point differences between numpy versions decide which bin it
    # falls in (seen: 0.371 vs 0.444 on the same piece).
    edges = np.unique((np.floor(edges * n - 0.5) + 0.5) / n)
    fb, pb = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if m.any():
            fb.append(np.exp(np.mean(np.log(f[m]))))
            pb.append(np.mean(p[m]))
    if len(fb) < 3:
        return np.nan
    beta = -np.polyfit(np.log10(fb), np.log10(pb), 1)[0]
    return float((beta + 1) / 2)


def _stats(d, per2, prefix):
    """alpha over all / within 2 bars / beyond 2 bars, plus std, for one deviation series."""
    r = {f"{prefix}n": len(d), f"{prefix}std_ms": float(d.std()) if len(d) else 0.0}
    if len(d) < MIN_EVENTS or d.std() < 1.0:   # quantized (only MIDI tick rounding left): DFA undefined
        r.update({f"{prefix}alpha": np.nan, f"{prefix}alpha_short": np.nan, f"{prefix}alpha_long": np.nan,
                  f"{prefix}psd_alpha_long": np.nan})
        return r
    r[f"{prefix}alpha"] = float(dfa(d)[0])
    r[f"{prefix}alpha_short"] = dfa_range(d, 4, per2)
    r[f"{prefix}alpha_long"] = dfa_range(d, 2 * per2, len(d) // 4)
    r[f"{prefix}psd_alpha_long"] = psd_alpha(d, 1.0 / per2)
    return r


def _curve(d, per_bar):
    """F(n) at fixed window sizes in bars, normalised by the series std. NaN where the window is too long."""
    F = np.full(len(CURVE_BARS), np.nan)
    if len(d) < MIN_EVENTS or d.std() < 1.0:
        return F
    sc = np.round(CURVE_BARS * per_bar).astype(int)
    ok = (sc >= 4) & (sc <= len(d) // 4)
    if ok.sum() >= 2:
        _, _, f = dfa(d, sc[ok])
        F[ok] = f / d.std()
    return F


def analyse_midi(midi_path, bpm, fit=True, return_curves=False, pattern_ref=None, t_min=0.0, t_max=np.inf):
    """Timing statistics per voice for one MIDI file.

    For each voice, two versions of the deviation series are analysed:
      (plain)  per-position mean over 2 bars removed (swing / fixed 2-bar pattern)
      detr_    pattern-aware detrending: per-(pattern cluster, position) mean removed (see pattern_detrend)
    pattern_ref = (notes, step_s, phase_s) of the shared quantized input piece. When given, pattern identity
    and 2-bar windows come from it, so every method is detrended with the same windows (paired).
    When None (free-running models), the file's own quantized pattern is used.
    Also reports the share of 2-bar windows whose pattern repeats (repeated_share).
    Only notes with t_min <= start < t_max are used (e.g. skip a model's prompt, cap all methods at 90 s)."""
    notes = [n for n in drum_notes(midi_path) if t_min <= n[0] < t_max]
    out, curves = [], []
    for voice, pitches in VOICES.items():
        t = onsets(notes, pitches)
        if len(t) < MIN_EVENTS:
            continue
        step, phase = fit_grid(t, bpm) if fit else (60.0 / bpm / 4.0, 0.0)
        raw, k = deviations(t, step, phase, remove_pattern=False, return_k=True)
        if len(raw) == 0:
            continue
        n_bars = max((t[-1] - t[0]) / (16 * step), 1e-9)
        per_bar = len(raw) / n_bars
        per2 = max(4, int(round(2 * per_bar)))
        plain = deviations(t, step, phase, remove_pattern=True)
        if pattern_ref is not None:
            rn, rs, rp = pattern_ref
            pats = window_patterns(rn, rs, rp)
            tt = t[np.abs(raw_all := (t - phase - np.round((t - phase) / step) * step) * 1000.0) < OFFGRID_MS]
            kr = np.round((tt - rp) / rs).astype(int)
            w, pos = kr // PATTERN_PERIOD, kr % PATTERN_PERIOD
        else:
            pats = window_patterns(notes, step, phase)
            w, pos = k // PATTERN_PERIOD, k % PATTERN_PERIOD
        lab = cluster_windows(pats)
        counts = np.bincount(list(lab.values())) if lab else np.array([0])
        detr, _ = pattern_detrend(raw, w, pos, lab)
        row = dict(voice=voice, onsets_per_2bars=per2, n_patterns=int(len(counts)),
                   repeated_share=float(counts[counts >= 2].sum() / max(1, counts.sum())))
        row.update(_stats(plain, per2, ""))
        row.update(_stats(detr, per2, "detr_"))
        out.append(row)
        if return_curves:
            for mode, series in (("plain", plain), ("detr", detr)):
                curves.append(dict(voice=voice, mode=mode, F=_curve(series, per_bar)))
    return (out, curves) if return_curves else out


def fgn(n, alpha, rng):
    """Gaussian noise with DFA exponent ~alpha (spectral synthesis, power spectrum ~ f^-(2*alpha-1))."""
    beta = 2 * alpha - 1
    f = np.fft.rfftfreq(n)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-beta / 2)
    spec = amp * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
    x = np.fft.irfft(spec, n)
    return (x - x.mean()) / x.std()

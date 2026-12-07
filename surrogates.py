"""Two extra baselines: IAAFT and two-component noise. Each re-times the quantized notes of every piece.

  iaaft    per voice, an IAAFT surrogate of the human piece's own deviation series: same power spectrum
           and same distribution of deviations as the human, but random phases. DFA and PSD depend only on
           the spectrum, so this baseline should match the human exponents at every scale; the repeat test
           (different seeds) should give ICC near 0. It checks that our exponents measure the spectrum and
           nothing else.
  twofgn   per voice, a fast weakly correlated component (fGn, alpha 0.65) plus a slow strongly correlated
           one (alpha 1.3, weight 0.5), std matched to the human. On synthetic series of 1500 onsets this
           gives alpha_short ~0.72, alpha_long ~0.95 and a single alpha ~0.81: an AMT-like crossover whose
           single exponent looks human. It shows the cancellation on real note patterns.

Writes outputs/iaaft<tag>/<id>.mid and outputs/twofgn<tag>/<id>.mid. Then run evaluate.py as usual.

Usage (venv active):  python surrogates.py            repeat run:  python surrogates.py --seed 1 --tag _s2
"""
import argparse
import os

import numpy as np
import pandas as pd

from dfa_lib import VOICES, drum_notes, fgn
from make_inputs import write_drums

TWO_FGN = dict(alpha_fast=0.65, alpha_slow=1.3, w_slow=0.5)


def iaaft(x, rng, n_iter=200):
    """Iterative amplitude-adjusted Fourier transform surrogate (Schreiber & Schmitz 1996)."""
    x = np.asarray(x, float)
    amp = np.abs(np.fft.rfft(x))
    sorted_x = np.sort(x)
    y = rng.permutation(x)
    for _ in range(n_iter):
        ph = np.angle(np.fft.rfft(y))
        y = np.fft.irfft(amp * np.exp(1j * ph), len(x))
        y = sorted_x[np.argsort(np.argsort(y))]
    return y


def voice_of(p):
    return next((v for v, ps in VOICES.items() if p in ps), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(1000 + a.seed)
    man = pd.read_csv("inputs/manifest.csv")
    for m in ("iaaft", "twofgn"):
        os.makedirs(f"outputs/{m}{a.tag}", exist_ok=True)
    for _, r in man.iterrows():
        human = sorted(drum_notes(r.human_midi))
        quant = sorted(drum_notes(r.quantized_midi))
        qt = np.array([s for s, _, _ in quant])
        out = {"iaaft": np.zeros(len(quant)), "twofgn": np.zeros(len(quant))}
        for voice in VOICES:
            ht = np.array([s for s, p, _ in human if voice_of(p) == voice])
            qi = np.array([i for i, (_, p, _) in enumerate(quant) if voice_of(p) == voice])
            if len(ht) < 16 or len(qi) < 16:
                continue
            k = np.round((ht - r.phase_s) / r.step_s)
            dev = ht - (r.phase_s + k * r.step_s)          # seconds, time order
            ok = np.abs(dev) < 0.06
            dev = dev[ok]
            sd = dev.std()
            n = len(qi)
            s_ia = iaaft(dev, rng)
            out["iaaft"][qi] = np.resize(s_ia, n)              # cycles if the voice has more quantized notes
            x = fgn(n, TWO_FGN["alpha_fast"], rng) + TWO_FGN["w_slow"] * fgn(n, TWO_FGN["alpha_slow"], rng)
            out["twofgn"][qi] = (x - x.mean()) / x.std() * sd
        for m, d in out.items():
            write_drums([(t + x, p, v) for (t, p, v), x in zip(quant, d)], f"outputs/{m}{a.tag}/{r.id}.mid")
    print(f"iaaft and twofgn written for {len(man)} pieces")


if __name__ == "__main__":
    main()

"""Step 2: non-AI baselines. Each one re-times the quantized notes of every evaluation piece.

  quantized    no timing variation at all
  white        Gaussian white-noise humanizer (what most DAWs do), std matched to the human piece
  pink08       1/f-type humanizer with DFA exponent 0.8 (Hennig et al. 2011), std matched
  shuffled     the human's own deviations in random order

Usage: python baselines.py   (run make_inputs.py first)
Repeat run for the seed-repeat test: python baselines.py --seed 1 --tag _s2
"""
import os

import numpy as np
import pandas as pd

from dfa_lib import drum_notes, fgn, VOICES
from make_inputs import write_drums


def pink_per_voice(notes, alpha, sd, rng):
    """Independent 1/f-type timing series for each drum voice, in time order."""
    d = np.zeros(len(notes))
    groups = {}
    for i, (_, p, _) in enumerate(notes):
        g = next((v for v, ps in VOICES.items() if p in ps), "other")
        groups.setdefault(g, []).append(i)
    for idx in groups.values():
        if len(idx) > 8:
            d[idx] = fgn(len(idx), alpha, rng) * sd
    return d


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for a repeat run, e.g. _s2 (use with --seed 1)")
    a = ap.parse_args()
    seed, tag = a.seed, a.tag
    rng = np.random.default_rng(seed)
    man = pd.read_csv("inputs/manifest.csv")
    for m in ["quantized", "white", "pink08", "shuffled"]:
        os.makedirs(f"outputs/{m}{tag}", exist_ok=True)
    for _, r in man.iterrows():
        human = sorted(drum_notes(r.human_midi))
        quant = sorted(drum_notes(r.quantized_midi))
        # deviation of every human note from its grid point (same order as quantized notes)
        k = np.round((np.array([s for s, _, _ in human]) - r.phase_s) / r.step_s)
        dev = np.array([s for s, _, _ in human]) - (r.phase_s + k * r.step_s)
        dev = dev[np.abs(dev) < 0.06]
        sd = dev.std()
        qt = np.array([s for s, _, _ in quant])
        n = len(quant)
        variants = {
            "quantized": np.zeros(n),
            "white": rng.normal(0, sd, n),
            "pink08": pink_per_voice(quant, 0.8, sd, rng),
            "shuffled": rng.choice(dev, n, replace=True) if len(dev) < n else rng.permutation(dev)[:n],
        }
        for m, d in variants.items():
            write_drums([(t + x, p, v) for (t, p, v), x in zip(quant, d)], f"outputs/{m}{tag}/{r.id}.mid")
    print(f"baselines written for {len(man)} pieces")


if __name__ == "__main__":
    main()

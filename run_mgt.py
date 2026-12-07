"""Monotonic Groove Transformer (Haki et al., MTG/UPF): groove -> full 9-voice drum pattern, 2 bars at a time.

The model takes a single-voice "monotonic groove" (one hit, velocity and timing offset per 16th step)
and generates a full drum pattern with its own velocities and timing offsets.

Two input conditions:
  --groove quantized : groove built from the quantized piece (offsets = 0). Does the model invent human-like timing?
  --groove human     : groove built from the human performance (with real offsets). Does the timing survive?

Writes outputs/mgt_<model>_<groove>/<id>.mid
Needs a clone of https://github.com/behzadhaki/MonotonicGrooveTransformer (pass --repo).

Usage: python run_mgt.py --repo path/to/MonotonicGrooveTransformer --groove quantized
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from dfa_lib import drum_notes
from make_inputs import write_drums

VOICE_PITCH = [36, 38, 42, 46, 43, 45, 48, 49, 51]  # KICK SNARE HH_CLOSED HH_OPEN TOM_LO TOM_MID TOM_HI CRASH RIDE


def groove_from(notes, step, phase):
    """Monotonic groove: for each 16th step, the loudest hit and its offset (fraction of a step, -0.5..0.5)."""
    g = {}
    for s, p, v in notes:
        x = (s - phase) / step
        k = int(np.round(x))
        if k < 0:
            continue
        off = float(np.clip(x - k, -0.5, 0.5))
        if k not in g or v > g[k][0]:
            g[k] = (v, off)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the MonotonicGrooveTransformer clone")
    ap.add_argument("--model", default="light_version", choices=["light_version", "heavy_version"])
    ap.add_argument("--groove", default="quantized", choices=["quantized", "human"])
    ap.add_argument("--threshold", type=float, default=0.5, help="hit probability threshold per voice")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mc-dropout", action="store_true",
                    help="keep dropout on at generation (stochastic output); needed for a meaningful repeat run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for a repeat run, e.g. _s2")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    from py_utils.utils import load_model  # noqa: E402  (from the MGT repo)
    cwd = os.getcwd()
    os.chdir(a.repo)
    model = load_model(a.model, f"trained_torch_models/{a.model}.model")
    os.chdir(cwd)

    man = pd.read_csv("inputs/manifest.csv")
    if a.limit:
        man = man.head(a.limit)
    torch.manual_seed(a.seed)
    if a.mc_dropout:
        model.train()  # dropout active -> each run differs
    out_dir = f"outputs/mgt_{a.model.split('_')[0]}_{a.groove}{'_mc' if a.mc_dropout else ''}{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    for _, r in man.iterrows():
        src = r.quantized_midi if a.groove == "quantized" else r.human_midi
        g = groove_from(drum_notes(src), r.step_s, r.phase_s)
        n_win = max(g) // 32 + 1
        x = torch.zeros((n_win, 32, 27))
        for k, (v, off) in g.items():
            w, s = divmod(k, 32)
            x[w, s, 2] = 1.0
            x[w, s, 11] = v / 127.0
            x[w, s, 20] = off
        with torch.no_grad():
            h, v, o = model.forward(x)  # each window is generated independently
            h = torch.sigmoid(h)
        notes = []
        for w in range(n_win):
            for s in range(32):
                for vi in range(9):
                    if h[w, s, vi] > a.threshold:
                        t = r.phase_s + (w * 32 + s + float(o[w, s, vi])) * r.step_s
                        notes.append((t, VOICE_PITCH[vi], int(np.clip(v[w, s, vi].item() * 127, 1, 127))))
        write_drums(notes, f"{out_dir}/{r.id}.mid")
    print(f"MGT: {len(man)} pieces written to {out_dir}/")


if __name__ == "__main__":
    main()

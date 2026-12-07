"""GrooVAE humanize: quantized piece -> 2-bar windows -> magenta.js (Node) -> stitched MIDI.

Writes outputs/groovae/<id>.mid
Needs Node.js and `npm install` inside the groovae/ folder (see README).

Usage: python run_groovae.py [--limit N] [--temperature 1.0] [--tag _s2]
Every run samples new latent codes, so a second run with --tag _s2 is an independent repeat.
"""
import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd

from dfa_lib import drum_notes
from make_inputs import write_drums

# GrooVAE uses 9 drum classes; map GMD pitches to the canonical pitch of each class
CANON = {36: 36, 35: 36, 38: 38, 40: 38, 37: 38, 42: 42, 22: 42, 44: 42, 46: 46, 26: 46,
         43: 43, 58: 43, 47: 45, 45: 45, 50: 48, 48: 48, 49: 49, 52: 49, 55: 49, 57: 49,
         51: 51, 53: 51, 59: 51}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="suffix for a repeat run, e.g. _s2 -> outputs/groovae_s2")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    man = pd.read_csv("inputs/manifest.csv")
    if a.limit:
        man = man.head(a.limit)
    pieces = []
    for _, r in man.iterrows():
        notes = drum_notes(r.quantized_midi)
        steps = {}
        for s, p, v in notes:
            k = int(round((s - r.phase_s) / r.step_s))
            if k < 0 or p not in CANON:
                continue
            steps.setdefault(k, {})[CANON[p]] = max(v, steps.get(k, {}).get(CANON[p], 0))
        n_win = max(steps) // 32 + 1
        windows = [[] for _ in range(n_win)]
        for k, d in steps.items():
            for p, v in d.items():
                windows[k // 32].append(dict(pitch=p, velocity=int(v), step=k % 32))
        qpm = 60.0 / (4 * r.step_s)
        pieces.append(dict(id=r.id, qpm=qpm, windows=windows))
    os.makedirs("work", exist_ok=True)
    json.dump(pieces, open(f"work/groovae_windows{a.tag}.json", "w"))
    subprocess.run(["node", os.path.join(here, "groovae", "groovae_humanize.js"),
                    f"work/groovae_windows{a.tag}.json", f"work/groovae_out{a.tag}.json", str(a.temperature)],
                   check=True, cwd=os.getcwd(), env={**os.environ, "NODE_PATH": os.path.join(here, "groovae", "node_modules")})
    out = json.load(open(f"work/groovae_out{a.tag}.json"))
    out_dir = f"outputs/groovae{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    man = man.set_index("id")
    for piece in out:
        r = man.loc[piece["id"]]
        win_len = 32 * r.step_s
        notes = [(r.phase_s + i * win_len + n["start"], n["pitch"], n["velocity"])
                 for i, w in enumerate(piece["windows"]) for n in w]
        write_drums(notes, f"{out_dir}/{piece['id']}.mid")
    print(f"GrooVAE: {len(out)} pieces written to {out_dir}/")


if __name__ == "__main__":
    main()

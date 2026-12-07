"""Step 1: pick the evaluation pieces and build the shared inputs.

Selects 4/4 'beat' performances of at least 60 s from the GMD validation + test splits
(the GMD-trained models did not see these during training).

Writes, for each piece:
  outputs/human/<id>.mid      original human performance
  inputs/quantized/<id>.mid   the same notes snapped to the fitted 16th grid (no microtiming)
  inputs/manifest.csv         id, bpm, step_s, phase_s, paths

Usage: python make_inputs.py --gmd path/to/groove
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
import pretty_midi

from dfa_lib import drum_notes, fit_grid, onsets, VOICES


def write_drums(notes, path, dur=0.05):
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=0, is_drum=True)
    for s, p, v in sorted(notes):
        s = max(0.0, float(s))
        inst.notes.append(pretty_midi.Note(velocity=int(np.clip(v, 1, 127)), pitch=int(p), start=s, end=s + dur))
    pm.instruments.append(inst)
    pm.write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gmd", required=True, help="folder that contains info.csv")
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--min-dur", type=float, default=60.0)
    a = ap.parse_args()

    info = pd.read_csv(os.path.join(a.gmd, "info.csv"))
    sel = info[(info.beat_type == "beat") & (info.time_signature == "4-4") & (info.duration >= a.min_dur)
               & (info.split.isin(a.splits.split(",")))]
    os.makedirs("outputs/human", exist_ok=True)
    os.makedirs("inputs/quantized", exist_ok=True)

    rows = []
    for _, r in sel.iterrows():
        pid = r["id"].replace("/", "_")
        src = os.path.join(a.gmd, r.midi_filename)
        notes = drum_notes(src)
        t_hh = onsets(notes, VOICES["hihat_ride"])
        t_all = np.sort([s for s, _, _ in notes])
        step, phase = fit_grid(t_hh if len(t_hh) > 100 else t_all, r.bpm)
        q = [(phase + np.round((s - phase) / step) * step, p, v) for s, p, v in notes]
        shutil.copy(src, f"outputs/human/{pid}.mid")
        write_drums(q, f"inputs/quantized/{pid}.mid")
        rows.append(dict(id=pid, bpm=r.bpm, step_s=step, phase_s=phase, split=r.split, drummer=r.drummer,
                         style=r["style"], duration=r.duration, human_midi=f"outputs/human/{pid}.mid",
                         quantized_midi=f"inputs/quantized/{pid}.mid"))
    pd.DataFrame(rows).to_csv("inputs/manifest.csv", index=False)
    print(f"{len(rows)} pieces written to inputs/manifest.csv")


if __name__ == "__main__":
    main()

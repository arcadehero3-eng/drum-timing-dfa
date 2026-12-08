"""Anticipatory Music Transformer (Thickstun et al. 2023): continue a human drum performance for a full minute.

Prompt = the first --prompt seconds of the human piece. The model generates the rest freely, so this tests
long-range timing without any 2-bar stitching. Only the drum part of the output is analysed.
Time resolution of the model is 10 ms, so expect some rounding noise.

Writes outputs/amt_<model>/<id>.mid
Needs: pip install transformers mido, plus the anticipation package:
       pip install git+https://github.com/jthickstun/anticipation.git

Usage: python run_amt.py --model stanford-crfm/music-medium-800k --limit 5
Repeat run for the seed-repeat test: python run_amt.py --seed 1 --tag _s2
Prompt ablation: python run_amt.py --prompt-from quantized --tag _qprompt
Note: output files contain the human prompt (first --prompt seconds); evaluate.py strips it.
"""
import argparse
import os
import threading
import time
import zlib

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from anticipation import ops
from anticipation.convert import events_to_midi, midi_to_events
from anticipation.sample import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stanford-crfm/music-medium-800k")
    ap.add_argument("--prompt", type=float, default=8.0, help="seconds of human performance used as prompt")
    ap.add_argument("--max-len", type=float, default=90.0, help="cap on generated length in seconds")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids-file", default=None, help="text file with one piece id per line: generate only these")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for a repeat run, e.g. _s2 (use with a different --seed)")
    ap.add_argument("--prompt-from", default="human", choices=["human", "quantized"],
                    help="quantized = prompt with the same notes snapped to the grid (no human microtiming)")
    ap.add_argument("--timeout", type=float, default=3600,
                    help="seconds per piece; a piece that takes longer is logged as hung and the script exits "
                         "with code 3 (restart it: that piece then gets a new seed, offset 7919 per retry)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model).to(dev)
    if dev == "cuda":
        model = model.half()
    model.eval()
    print(f"loaded {a.model} on {dev}")

    man = pd.read_csv("inputs/manifest.csv")
    if a.ids_file:
        keep = set(open(a.ids_file).read().split())
        man = man[man.id.isin(keep)]
    if a.limit:
        man = man.head(a.limit)
    out_dir = f"outputs/amt_{a.model.split('/')[-1]}{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    hung_log = f"{out_dir}/hung.txt"   # one line per hang: piece id
    for _, r in man.iterrows():
        path = f"{out_dir}/{r.id}.mid"
        if os.path.exists(path):
            continue
        retries = open(hung_log).read().split().count(r.id) if os.path.exists(hung_log) else 0
        t0 = time.time()
        done = threading.Event()

        def watchdog(pid=r.id):
            if not done.wait(a.timeout):
                with open(hung_log, "a") as fh:
                    fh.write(pid + "\n")
                print(f"{pid}: no result after {a.timeout:.0f} s, logged in {hung_log}; exiting with code 3", flush=True)
                os._exit(3)

        threading.Thread(target=watchdog, daemon=True).start()
        torch.manual_seed(a.seed * 100003 + zlib.crc32(r.id.encode()) % 100003 + 7919 * retries)  # per piece, reproducible
        if retries:
            print(f"{r.id}: retry {retries} with seed offset {7919 * retries}")
        events = midi_to_events(r.human_midi if a.prompt_from == "human" else r.quantized_midi)
        prompt = ops.clip(events, 0, a.prompt, clip_duration=False)
        end = min(float(r.duration), a.max_len)
        with torch.no_grad():
            gen = generate(model, start_time=a.prompt, end_time=end, inputs=prompt, top_p=a.top_p)
        events_to_midi(gen).save(path)
        done.set()
        print(f"{r.id}: {end:.0f} s generated in {time.time() - t0:.0f} s")
    print(f"AMT: pieces written to {out_dir}/")


if __name__ == "__main__":
    main()

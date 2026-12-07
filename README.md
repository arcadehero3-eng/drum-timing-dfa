# Scale-resolved timing correlations in AI drum generators

Code for the ISMIR 2027 submission "Human-like for the Wrong Reasons? Scale-Resolved Timing Correlations in AI Drum Generators" (anonymous for review).

It builds paired inputs from the Groove MIDI Dataset (GMD), runs three drum generators and six baselines on them, and compares each output with the human performance of the same piece using scale-resolved DFA, a spectral check and a multi-seed repeat test.

## Setup

- Python 3.11: `pip install -r requirements.txt`, plus PyTorch for MGT and AMT.
- GrooVAE runs through magenta.js: install Node.js, then `npm install` inside `groovae/`.
- MGT: clone the Monotonic Groove Transformer repository and pass its path with `--repo`.
- AMT: the Hugging Face models `stanford-crfm/music-medium-800k` and `stanford-crfm/music-small-800k`.
- Data: download the GMD (MIDI-only version, CC BY 4.0) and pass the folder that contains `info.csv`.

## Pipeline

Run from one working folder. The held-out set (44 pieces) and the full set (233 pieces) are separate folders.

| Step | Command | Output |
|---|---|---|
| Inputs | `python make_inputs.py --gmd path/to/groove` (add `--splits train,validation,test` for the full set) | `inputs/manifest.csv`, quantized MIDI, human MIDI |
| Baselines | `python baselines.py` and `python surrogates.py` | quantized, white, 1/f, shuffled, IAAFT, two-fGn |
| GrooVAE | `python run_groovae.py [--temperature 1.0]` | `outputs/groovae/` |
| MGT | `python run_mgt.py --repo ... --groove {human,quantized} [--mc-dropout]` | `outputs/mgt_*` |
| AMT | `python run_amt.py --max-len 300` (`run_amt_loop.bat` restarts stalled runs) | `outputs/amt_*` |
| Repeat runs | the same commands with `--seed N --tag _sN` | `outputs/*_sN` |
| Exponents | `python evaluate.py` (set `DRUMDFA_MAX_T=300` for the full set; `DRUMDFA_OUT` picks the results folder) | `results/alpha_all.csv`, `dfa_curves.csv`, `summary.txt` |
| Repeat test | `python repeat_multi.py` | bar-level ICC |
| Tempo and drift | `python tempo_check.py`, `python spline_check.py` | 8-bar tempo check, 16-bar spline check |

## Paper numbers and figures

- `analysis/paper_stats.py`: drummer-level cluster bootstrap, Holm correction, scale-split sensitivity (Tables 2 and 3, Section 5).
- `analysis/synthetic_checks.py`: fGn calibration, detrending and rounding checks (Section 4).
- `analysis/iaaft_check.py`: IAAFT on the analysed deviation series (Section 5.2).
- `analysis/barshare.py`: bar-level share of timing variance explained by the pattern sequence (Section 5.4).
- `analysis/make_figures.py`: Figures 1 and 2.
- `stats_check.py`: bootstrap and fGn calibration used in development.

The core measures are in `dfa_lib.py`: grid fitting, deviation series, DFA, split exponents, PSD slope and pattern-aware detrending.

## License

MIT (see LICENSE). GMD and the models keep their own licenses.

# Scale-resolved timing correlations in AI drum generators

Code for the ISMIR 2027 submission "Human-like for the Wrong Reasons? Scale-Resolved Timing Correlations in Three Open Symbolic Drum Generators" (anonymous for review).

It builds paired inputs from the Groove MIDI Dataset (GMD), runs three drum generators (GrooVAE, the Monotonic Groove Transformer and the Anticipatory Music Transformer; six model variants) and six baselines on them, and compares each output with the human performance of the same piece using scale-resolved DFA, a spectral check and a multi-seed repeat test.

## Setup

- Python 3.11: `pip install -r requirements.txt`, plus PyTorch for MGT and AMT.
- GrooVAE runs through magenta.js: install Node.js, then `npm install` inside `groovae/`.
- MGT: clone the Monotonic Groove Transformer repository and pass its path with `--repo`. `--model light_version` (default) or `heavy_version`.
- AMT: the Hugging Face models `stanford-crfm/music-medium-800k`, `stanford-crfm/music-small-800k` and `stanford-crfm/music-large-800k` (about 3 GB).
- Data: download the GMD (MIDI-only version, CC BY 4.0) and pass the folder that contains `info.csv`.

## Pipeline

Run from one working folder. The held-out set (44 pieces) and the full set (233 pieces) are separate folders. `ids_large.txt` lists the 92 full-set pieces used for AMT large: a random sample (seed 2027) of about half of each drummer's pieces.

| Step | Command | Output |
|---|---|---|
| Inputs | `python make_inputs.py --gmd path/to/groove` (add `--splits train,validation,test` for the full set) | `inputs/manifest.csv`, quantized MIDI, human MIDI |
| Baselines | `python baselines.py` and `python surrogates.py` | quantized, white, 1/f, shuffled, IAAFT, two-fGn |
| GrooVAE | `python run_groovae.py [--temperature 1.0]` | `outputs/groovae/` |
| GrooVAE temperature check | `python run_groovae.py --temperature 0.5 --tag _t05` (and `_t05_s2`, `_t05_s3` with `--seed`; likewise 1.5 with `_t15`) | `outputs/groovae_t05*`, `outputs/groovae_t15*` |
| MGT | `python run_mgt.py --repo ... --model {light_version,heavy_version} --groove {human,quantized} [--mc-dropout]` | `outputs/mgt_light_*`, `outputs/mgt_heavy_*` |
| AMT | `python run_amt.py --model stanford-crfm/music-medium-800k --max-len 300` (likewise `music-small-800k`; `run_amt_loop.bat` restarts stalled runs) | `outputs/amt_*` |
| AMT large (full set) | `python run_amt.py --model stanford-crfm/music-large-800k --max-len 300 --ids-file ids_large.txt` | `outputs/amt_music-large-800k/` |
| AMT quantized prompt | `python run_amt.py --prompt-from quantized --tag _qprompt` | `outputs/amt_*_qprompt` |
| Repeat runs | the same commands with `--seed N --tag _sN` | `outputs/*_sN` |
| Exponents | `python evaluate.py` (set `DRUMDFA_MAX_T=300` for the full set; `DRUMDFA_OUT` picks the results folder) | `results/alpha_all.csv`, `dfa_curves.csv`, `summary.txt` |
| Repeat test | `python repeat_multi.py` | bar-level ICC |
| Tempo and drift | `python tempo_check.py`, `python spline_check.py` | 8-bar tempo check, 16-bar spline check |

## Paper numbers and figures

- `analysis/paper_stats.py`: drummer-level cluster bootstrap, Holm correction over the 45 AMT tests (three model sizes, three voices, five measures), leave-one-drummer-out check and scale-split sensitivity (Table 3, Section 5.2). Usage: `python analysis/paper_stats.py <full alpha_all.csv> <full dfa_curves.csv> <held-out alpha_all.csv> <out dir>`.
- `analysis/synthetic_checks.py`: fGn calibration, detrending and rounding checks (Section 4).
- `analysis/iaaft_check.py`: IAAFT on the analysed deviation series (Section 5.2).
- `tempo_check.py` and `spline_check.py`: local tempo in 8-bar blocks and the 16-bar spline check (Section 5.3).
- `repeat_multi.py`: multi-seed repeat test, bar-level ICC(1) (Table 2, Figure 2, Section 5.4).
- `analysis/barshare.py`: bar-level share of timing variance explained by the pattern sequence (supplementary).
- `analysis/make_figures.py`: Figures 1 and 2.
- `stats_check.py`: bootstrap and fGn calibration used in development.

The core measures are in `dfa_lib.py`: grid fitting, deviation series, DFA, split exponents, PSD slope and pattern-aware detrending.

## License

MIT (see LICENSE). GMD and the models keep their own licenses.

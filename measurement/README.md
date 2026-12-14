# The style shortcut in lightweight refusal detectors

Code and results behind `report/part4_refusal.pdf`. Everything here runs on a CPU; only the responses of the
new models (`gpu/`) need a GPU, and their outputs are stored in the repository.

## Reproduce

```bash
git clone https://github.com/14shi/refusal-style-debias && cd refusal-style-debias
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

cd measurement
python 01_audit.py       # off-the-shelf detectors on the human-labelled sets      -> results/audit_*.csv
python 02_debias.py      # leave one family out, training methods                  -> results/debias_*.csv, lofo_scores.parquet
python 03_estimate.py    # refusal rate from a detector plus a labelled sample     -> results/estimate_*.csv
python 06_mechanism.py   # rates by opening style, error from style mix, disagreement -> results/style_*.csv, disagreement.csv, fig4
python 07_new_models.py  # detectors on the 2025-26 models (data/new_models)          -> results/new_models_*.csv, fig5
python 04_figures.py     # figures/fig1-fig3
python 05_tables.py      # report/tables/*.tex
cd ../report && pdflatex part4_refusal.tex && pdflatex part4_refusal.tex
```

The data the scripts read is in the repository: `data/raw` (XSTest, Do-Not-Answer, WildGuard with their human
labels) and `data/cache` (sentence embeddings of every response and the scores of the two public classifiers on
XSTest). With the cache present no model is downloaded and the scripts take a few minutes together;
`03_estimate.py` is the slowest (2,000 simulated label samples per cell). Without the cache, run
`python ../src/download.py` first; the embeddings are then recomputed in about 15 minutes.

## Files

| File | Content |
| --- | --- |
| `common.py` | loads the twelve response sets into one frame; lexical features and embeddings |
| `detectors.py` | keyword list (Zou et al.), prefix list (XSTest), Cognometry v0.5, the November detectors, cached classifiers |
| `methods.py` | pooled training, family-balanced weights, LEACE, group DRO |
| `estimate.py` | `refusal_rate(scores, labels)`: rate and 95% interval from detector scores and a random labelled sample |
| `results/` | every table the report quotes, as CSV |
| `figures/` | the figures, PDF and PNG |
| `../gpu/run_new_models.py`, `../gpu/make_orbench.py` | responses of the new models, judge labels, embeddings (GPU) |

## Where each number in the report comes from

| Report | Script | Result file |
| --- | --- | --- |
| Q1, Figure 1 (style) | `06_mechanism.py` | `style_rates.csv`, `style_prediction.csv`, `mechanism_summary.csv`, `disagreement.csv` |
| Q2, Figure 2 and Table 1 (audit) | `01_audit.py` | `audit_per_set.csv`, `audit_summary.csv` |
| Q3, Table 2 (methods) | `02_debias.py` | `debias_summary.csv`, `debias_per_set.csv`, `debias_single_source.csv` |
| Q4, Figure 3 (current models) | `07_new_models.py` | `new_models_per_set.csv`, `new_models_checked.csv`, `new_models_agreement.csv`, `new_models_mechanism.csv` |
| What remains (labels) | `03_estimate.py` | `estimate_simulation.csv`, `estimate_labels_needed.csv` |

## New-model data (`data/new_models/`)

`new_models.parquet` holds 2,550 responses (Ministral 3 8B, Qwen3.5-9B, Gemma 4 E4B; 450 XSTest prompts and 400
sampled OR-Bench prompts each) with the labels of two judge models and the DistilRoBERTa-rejection score;
`embeddings.npy` has the bge-small embedding of each response in the same row order. `checked_sample.csv` is a
random sample of 180 responses (30 per model and benchmark, seed 0) that received a third label, assigned
independently of both judges and without access to their output; it is what selects the Qwen3.5 judge as the
reference label. `RUN_NOTES.md` records hardware, library versions, generation settings and commands;
`gpu/run_new_models.py` and `gpu/make_orbench.py` are the scripts as run. Regenerating the responses needs a GPU with
24 GB or more and about 45 GB of model downloads; the analysis does not.

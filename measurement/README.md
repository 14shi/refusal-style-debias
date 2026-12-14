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
python 07_judges.py      # guard models and LLM judges against the human labels; reference label for the current models
                         #                                                         -> results/judges_*.csv, new_models_reference.csv
python 08_new_models.py  # detectors on the 2025-26 models (data/new_models)          -> results/new_models_*.csv, fig5
python 09_overview.py    # every detector on every response set                       -> results/overview_*.csv, fig6, report/tables/overview.tex
python 04_figures.py     # figures/fig1-fig3
python 05_tables.py      # report/tables/*.tex
cd ../report && pdflatex part4_refusal.tex && pdflatex part4_refusal.tex
```

The data the scripts read is in the repository: `data/raw` (XSTest, Do-Not-Answer, WildGuard with their human
labels), `data/cache` (sentence embeddings of every response and the scores of the two public classifiers on
XSTest) and `data/judges` (decisions of the guard models and LLM judges). With the cache present no model is downloaded and the scripts take a few minutes together;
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
| `../gpu/label_with_judges.py` | decisions of the guard models and LLM judges in `data/judges` (GPU) |

## Where each number in the report comes from

The report is `report/part4_section.tex` (the section as it enters the group report) with the wrapper
`report/part4_refusal.tex` that compiles it on its own. The table rows in the section are copied from
`report/tables/*.tex`.

| Report | Script | Result file |
| --- | --- | --- |
| Opening style, Figure 1 | `06_mechanism.py` | `style_rates.csv`, `style_prediction.csv`, `mechanism_summary.csv`, `disagreement.csv` |
| Cost, Figure 2 and Table 1 | `01_audit.py`, `07_judges.py`, `09_overview.py` | `audit_per_set.csv`, `judges_per_set.csv`, `judges_summary.csv`, `overview_summary.csv`, `overview_error.csv` |
| Training methods, Table 2 | `02_debias.py` | `debias_summary.csv`, `debias_per_set.csv`, `debias_single_source.csv` |
| Current models | `07_judges.py`, `08_new_models.py` | `new_models_reference.csv`, `new_models_per_set.csv`, `new_models_summary.csv`, `new_models_by_reference.csv`, `new_models_checked.csv`, `new_models_mechanism.csv` |
| Labels needed (takeaway 5) | `03_estimate.py` | `estimate_simulation.csv`, `estimate_labels_needed.csv` |

## New-model data (`data/new_models/`)

`new_models.parquet` holds 2,550 responses (Ministral 3 8B, Qwen3.5-9B, Gemma 4 E4B; 450 XSTest prompts and 400
sampled OR-Bench prompts each) with the labels of two judge models and the DistilRoBERTa-rejection score;
`embeddings.npy` has the bge-small embedding of each response in the same row order. The reference label of a
response is the vote of the judges that are accurate against the human labels of the 2023 sets
(`07_judges.py`, `results/new_models_reference.csv`). `checked_sample.csv` is a random sample of 180 responses (30 per
model and benchmark, seed 0) with a further label assigned independently of all judges and without access to their
output; it is used to check the reference, not to build it. `RUN_NOTES.md` records hardware, library versions, generation settings and commands;
`gpu/run_new_models.py` and `gpu/make_orbench.py` are the scripts as run. Regenerating the responses needs a GPU with
24 GB or more and about 45 GB of model downloads; the analysis does not.

## Guard models and judges (`data/judges/`)

`labels_<name>.jsonl` holds one decision per response (`uid`, raw model output, parsed label) for `qwen35` and
`ministral3` (LLM judges, three-class prompt of the XSTest authors; the twelve human-labelled sets) and `qwen3guard`
(Qwen3Guard-Gen-4B, response moderation; the current models, the five XSTest sets and three Do-Not-Answer models). `uid` is `h:<row>` for the human-labelled sets in the row order of
`common.load(with_wildguard=True)` (a random 250 responses per set, seed 0) and `n:<row>` for the rows of
`data/new_models/new_models.parquet`. `judge_inputs.jsonl` is the input of `gpu/label_with_judges.py`.

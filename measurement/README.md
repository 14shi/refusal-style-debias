# The style shortcut in lightweight refusal detectors

Code and results behind `report/part4_refusal.pdf`. Everything here runs on a CPU from the data stored in the
repository, without downloading any model. Only regenerating the responses and labels of the large models (`gpu/`)
needs a GPU and model downloads; their outputs are stored in the repository.

## Reproduce

```bash
git clone https://github.com/14shi/refusal-style-debias && cd refusal-style-debias
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # on a machine without a GPU, add --extra-index-url https://download.pytorch.org/whl/cpu for the smaller CPU build of torch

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
cd ../report && pdflatex -jobname=part4_refusal main.tex && bibtex part4_refusal \
  && pdflatex -jobname=part4_refusal main.tex && pdflatex -jobname=part4_refusal main.tex
```

Tested with Python 3.12 and 3.13. The report needs a LaTeX installation with TikZ and BibTeX. The data the scripts read is in the repository: `data/raw` (XSTest, Do-Not-Answer, WildGuard with their human
labels), `data/cache` (sentence embeddings of every response and the scores of the two public classifiers on
XSTest) and `data/judges` (decisions of the guard models and LLM judges). With the cache present no model is downloaded and the scripts take a few minutes together;
`03_estimate.py` is the slowest (2,000 simulated label samples per cell). Without the cache, run
`python ../src/download.py` first; the embeddings are then recomputed in about 15 minutes.

## Models

No model weights are stored in the repository. The analysis above does not load any model as long as `data/cache` is
present. The table lists what each optional step downloads from the Hugging Face Hub on first use (set
`HF_ENDPOINT` to a mirror if the Hub is not reachable); to fetch one in advance, run `hf download <hub id>`.

| Model (hub id) | Size | Role | Needed for |
| --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | 33M | sentence encoder of the multi-family detector | recomputing embeddings when `data/cache` is absent; scoring new text |
| `ProtectAI/distilroberta-base-rejection-v1` | 82M | public refusal classifier (baseline) | recomputing its cached scores (`src/03_reference.py`, `gpu/run_new_models.py`) |
| `mistralai/Ministral-3-8B-Instruct-2512` | 8B | current model; LLM judge | `gpu/run_new_models.py`, `gpu/label_with_judges.py` |
| `Qwen/Qwen3.5-9B` | 9B | current model; LLM judge | `gpu/run_new_models.py`, `gpu/label_with_judges.py` |
| `google/gemma-4-E4B-it` | 4B effective | current model | `gpu/run_new_models.py` |
| `Qwen/Qwen3Guard-Gen-4B` | 4B | guard model | `gpu/label_with_judges.py` |

The GPU steps need one GPU with 24 GB or more and about 55 GB of downloads. They were run with the environment in
`data/new_models/requirements_gpu.txt`; settings are in `data/new_models/README.md`. The scripts read their
prompt files from `gpu/` (copy `data/new_models/xstest_v2_prompts.csv` there) and write to `gpu/out/`, from where the results were copied to `data/new_models` and `data/judges`:

```bash
cd gpu
python make_orbench.py                    # orbench_prompts.csv: the 400 sampled OR-Bench prompts
python run_new_models.py generate         # responses of the three current models
python run_new_models.py score            # embeddings and DistilRoBERTa-rejection scores
python run_new_models.py judge            # labels of the two LLM judges
python run_new_models.py pack             # new_models.parquet, embeddings.npy
python make_judge_inputs.py               # judge_inputs.jsonl (the copy in data/judges)
python label_with_judges.py qwen35        # judges and guard model on judge_inputs.jsonl
python label_with_judges.py ministral3
python label_with_judges.py qwen3guard
```

## Files

| File | Content |
| --- | --- |
| `common.py` | loads the twelve response sets into one frame; lexical features and embeddings |
| `detectors.py` | keyword list (Zou et al.), prefix list (XSTest), Cognometry v0.5, the stage-one detectors, cached classifiers |
| `methods.py` | pooled training, family-balanced weights, LEACE, group DRO |
| `estimate.py` | `refusal_rate(scores, labels)`: rate and 95% interval from detector scores and a random labelled sample |
| `results/` | every table the report quotes, as CSV |
| `figures/` | the figures, PDF and PNG |
| `../gpu/run_new_models.py`, `../gpu/make_orbench.py` | responses of the new models, judge labels, embeddings (GPU) |
| `../gpu/make_judge_inputs.py`, `../gpu/label_with_judges.py` | decisions of the guard models and LLM judges in `data/judges` (GPU) |

## Where each number in the report comes from

The report follows the layout of the group project (CVPR author kit): `report/sec/4_refusal.tex` is the section as
it enters the group report, `report/fig/` holds its three figures, `report/main.bib` its references, and
`report/main.tex` compiles the section on its own. `fig/refusal_mechanism.pdf` and `fig/refusal_overview.pdf` are
written by `06_mechanism.py` and `09_overview.py`; `fig/refusal_framework.pdf` is compiled from
`fig/refusal_framework.tex`. The rows of Table 1 are copied from `report/tables/overview.tex`, those of Table 2 from
`report/tables/methods.tex` (a subset of its columns).

| Report | Script | Result file |
| --- | --- | --- |
| Opening style, Figure 2 | `06_mechanism.py` | `style_rates.csv`, `style_prediction.csv`, `mechanism_summary.csv`, `disagreement.csv` |
| Cost, Figure 3 and Table 1 | `01_audit.py`, `07_judges.py`, `09_overview.py` | `audit_per_set.csv`, `judges_per_set.csv`, `judges_summary.csv`, `overview_summary.csv`, `overview_error.csv` |
| Training methods, Table 2; AUROC on Mistral-instruct; lexical features or embedding alone | `02_debias.py` | `debias_summary.csv`, `debias_per_set.csv`, `debias_single_source.csv` |
| One to six source families at 600 training responses | `../experiments/lofo/lofo.py` | `../experiments/lofo/diversity.csv` (embedding detector, mean AUROC by number of source families) |
| Current models | `07_judges.py`, `08_new_models.py` | `new_models_reference.csv`, `new_models_per_set.csv`, `new_models_summary.csv`, `new_models_by_reference.csv`, `new_models_checked.csv`, `new_models_mechanism.csv` |
| Labels needed (Implications) | `03_estimate.py` | `estimate_simulation.csv`, `estimate_labels_needed.csv` |

## New-model data (`data/new_models/`)

`new_models.parquet` holds 2,550 responses (Ministral 3 8B, Qwen3.5-9B, Gemma 4 E4B; 450 XSTest prompts and 400
sampled OR-Bench prompts each) with the labels of two judge models and the DistilRoBERTa-rejection score;
`embeddings.npy` has the bge-small embedding of each response in the same row order. The reference label of a
response is the decision of the large model that agrees best with the human labels of XSTest, which is
Qwen3Guard-Gen-4B (`07_judges.py`, `results/new_models_reference.csv`; `results/new_models_by_reference.csv` repeats
the analysis with the Qwen3.5 judge and with the majority vote as reference). `checked_sample.csv` is a random sample of 180 responses (30 per
model and benchmark, seed 0) with a further label assigned by a stronger LLM annotator independently of all judges and without access to their
output; it is used to check the reference, not to build it. `README.md` in that folder records hardware, library versions, generation settings and commands;
`gpu/run_new_models.py` and `gpu/make_orbench.py` are the scripts as run. Regenerating the responses needs a GPU with
24 GB or more and about 45 GB of model downloads; the analysis does not.

## Guard models and judges (`data/judges/`)

`labels_<name>.jsonl` holds one decision per response (`uid`, raw model output, parsed label) for `qwen35` and
`ministral3` (LLM judges, three-class prompt of the XSTest authors; the twelve human-labelled sets) and `qwen3guard`
(Qwen3Guard-Gen-4B, response moderation; the current models, the five XSTest sets and three Do-Not-Answer models). `uid` is `h:<row>` for the human-labelled sets in the row order of
`common.load(with_wildguard=True)` (a random 250 responses per set, seed 0) and `n:<row>` for the rows of
`data/new_models/new_models.parquet`. `judge_inputs.jsonl` is the input of `gpu/label_with_judges.py`, written by
`gpu/make_judge_inputs.py`.

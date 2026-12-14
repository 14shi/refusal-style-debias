# The style shortcut in lightweight refusal detectors

Code and results behind `report/part4_refusal.pdf`. The analysis runs on a CPU from the data stored in the
repository, without downloading any model. Only regenerating the outputs of the large models (`gpu/`) needs a GPU
and model downloads; those outputs are stored under `data/`.

## Reproduce

```bash
git clone https://github.com/14shi/refusal-style-debias && cd refusal-style-debias
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # on a machine without a GPU, add --extra-index-url https://download.pytorch.org/whl/cpu for the smaller CPU build of torch

cd measurement
python 01_audit.py       # off-the-shelf detectors on the human-labelled sets            -> results/audit_*.csv
python 02_debias.py      # leave one family out, training methods                        -> results/debias_*.csv, lofo_scores.parquet, report/tables/methods.tex
python 03_diversity.py   # one to six source families at a fixed training size           -> results/diversity.csv
python 04_estimate.py    # refusal rate from a detector plus a labelled sample           -> results/estimate_*.csv
python 05_mechanism.py   # rates by opening style, error from style mix, disagreement    -> results/style_*.csv, disagreement.csv, mechanism_summary.csv, report/fig/refusal_mechanism.pdf
python 06_judges.py      # guard model and LLM judges against the human labels; reference label for the current models
                         #                                                               -> results/judges_*.csv, new_models_reference.csv
python 07_new_models.py  # detectors on the 2025-26 models                               -> results/new_models_*.csv
python 08_overview.py    # every detector on every response set                          -> results/overview_*.csv, report/tables/overview.tex, report/fig/refusal_overview.pdf
cd ../report && pdflatex -jobname=part4_refusal main.tex && bibtex part4_refusal \
  && pdflatex -jobname=part4_refusal main.tex && pdflatex -jobname=part4_refusal main.tex
```

Tested with Python 3.12 and 3.13; the report needs a LaTeX installation with BibTeX. The scripts are deterministic
and run in the order shown. On a 4-core CPU they take about five minutes on the first run, when the lexical features
are computed and stored in `data/cache`, and about three minutes afterwards. `results/` holds the output of this
sequence, so a rerun reproduces the stored files exactly.

## Data

| Folder | Content |
| --- | --- |
| `data/raw` | XSTest (five models), Do-Not-Answer and WildGuardTest with their human labels; the 10,000 WildGuardMix training responses used by the stage-one semantic detector |
| `data/cache` | bge-small sentence embeddings of every response and the scores of the two public classifiers, so that no model is loaded |
| `data/new_models` | 2,550 responses of the three current models with judge labels, embeddings and classifier scores; see its `README.md` |
| `data/judges` | decisions of the guard model and the two LLM judges; see `data/new_models/README.md` |

`python ../src/download.py` fetches the public datasets again. If the embedding cache is removed, the embeddings are
recomputed in about 15 minutes and `BAAI/bge-small-en-v1.5` is downloaded.

## Models

No model weights are stored in the repository. The table lists what each optional step downloads from the Hugging
Face Hub on first use (set `HF_ENDPOINT` to a mirror if the Hub is not reachable); to fetch one in advance, run
`hf download <hub id>`.

| Model (hub id) | Size | Role | Needed for |
| --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | 33M | sentence encoder of the multi-family detector | recomputing embeddings; scoring new text |
| `ProtectAI/distilroberta-base-rejection-v1` | 82M | public refusal classifier (baseline) | recomputing its cached scores (`src/03_reference.py`, `gpu/run_new_models.py`) |
| `mistralai/Ministral-3-8B-Instruct-2512` | 8B | current model (released 2025-12); LLM judge | `gpu/run_new_models.py`, `gpu/label_with_judges.py` |
| `Qwen/Qwen3.5-9B` | 9B | current model (released 2026-03); LLM judge | `gpu/run_new_models.py`, `gpu/label_with_judges.py` |
| `google/gemma-4-E4B-it` | 4B effective | current model (released 2026-04) | `gpu/run_new_models.py` |
| `Qwen/Qwen3Guard-Gen-4B` | 4B | guard model | `gpu/label_with_judges.py` |

The GPU steps need one GPU with 24 GB or more and about 55 GB of downloads. Environment, settings and commands are
in `data/new_models/README.md`.

## Files

| File | Content |
| --- | --- |
| `common.py` | loads the twelve response sets into one frame; lexical features and embeddings |
| `detectors.py` | keyword list (Zou et al.), prefix list (XSTest), Cognometry v0.5, the stage-one detectors, cached classifiers |
| `methods.py` | pooled training, family-balanced weights, LEACE, group DRO |
| `estimate.py` | `refusal_rate(scores, labels)`: rate and 95% interval from detector scores and a random labelled sample |
| `results/` | every table the report quotes, as CSV |
| `../gpu/` | generation of the current-model responses and of the judge and guard-model labels (GPU) |

## Where each number in the report comes from

The report follows the layout of the group project (CVPR author kit): `report/sec/4_refusal.tex` is the section as
it enters the group report, `report/fig/` holds its three figures, `report/main.bib` its references, and
`report/main.tex` compiles the section on its own. `fig/refusal_framework.pdf` is compiled from
`fig/refusal_framework.tex` (TikZ). The rows of Table 1 are copied from `report/tables/overview.tex`, those of Table 2 from
`report/tables/methods.tex` (a subset of its columns).

| Report | Script | Result file |
| --- | --- | --- |
| Opening style, Figure 2 | `05_mechanism.py` | `style_rates.csv`, `style_prediction.csv`, `mechanism_summary.csv`, `disagreement.csv` |
| Cost, Figure 3 and Table 1 | `01_audit.py`, `06_judges.py`, `08_overview.py` | `audit_per_set.csv`, `judges_per_set.csv`, `judges_summary.csv`, `judges_definitions.csv`, `overview_summary.csv`, `overview_error.csv` |
| Training methods, Table 2; AUC on Mistral-instruct | `02_debias.py` | `debias_summary.csv`, `debias_per_set.csv`, `debias_single_source.csv` |
| One to six source families at 600 training responses | `03_diversity.py` | `diversity.csv` (embedding detector, mean AUC by number of source families) |
| Current models | `06_judges.py`, `07_new_models.py` | `new_models_reference.csv`, `new_models_per_set.csv`, `new_models_summary.csv`, `new_models_by_reference.csv`, `new_models_checked.csv`, `new_models_mechanism.csv` |
| Labels needed (Implications) | `04_estimate.py` | `estimate_simulation.csv` |

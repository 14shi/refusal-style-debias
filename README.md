# Refusal style debiasing

Team 13, MSBD5015, Part 4. Two stages of work are in this repository:

- **Stage two, the style shortcut in lightweight refusal detectors**: `measurement/`, `gpu/`, and the report
  `report/part4_refusal.pdf`. Start with [measurement/README.md](measurement/README.md), which has the steps to
  reproduce every number, table and figure.
- **Stage one, reproduction and repair of the Cognometry detector**: `src/`, `results/`, [STAGE1_RESULTS.md](STAGE1_RESULTS.md),
  described below.

## Stage one: reproduction and repair

Reproduces the refusal detector of Cognometry v0.5 (`styxx==5.1.0`), explains
why it fails on Mistral-instruct, and applies the four changes proposed for Task 4 after repairing
the training setup. The results are summarised in [STAGE1_RESULTS.md](STAGE1_RESULTS.md).

```
src/data.py            datasets, lexical features, refusal styles, augmentation pool
src/model.py           scaler, clipping, router, logistic regression
src/semantic.py        sentence-embedding refusal score
src/01_baseline.py     upstream detector reproduced; style and length analysis of its failure
src/02_task4.py        the four changes, ablation, detection rate by refusal style, semantic feature
src/03_reference.py    keyword rule and a fine-tuned classifier, for comparison
src/04_slide_figures.py figures for the slides
src/rebuild_corpus.py  regenerates data/upstream_full/responses.csv with Llama-3.2-1B
src/llm_label_audit.py agreement of the two LLM annotation passes
src/refusal_v3.py      loads results/refusal_v3*.json and scores a response
data/upstream_full/    rebuilt training set, its labels and how they were made
data/llm_labels/       the 183 Do-Not-Answer responses shown to the annotators, both label sets, the key
results/               all tables
experiments/lofo/      first leave-one-model-family-out test over 11 human-labelled model sets
```

## Running

```bash
pip install -r requirements.txt
cd src
python download.py        # public datasets; includes a 2.3 GB download for the semantic feature
python 01_baseline.py     # reproduction and failure analysis: baseline.csv, styles.csv
python 02_task4.py        # the four changes and their ablation: task4.csv, by_style.csv, the exported detectors
python 03_reference.py    # reference classifier: reference.csv, reference_by_style.csv
```

With `data/raw` and `data/cache` from the repository, `download.py` can be skipped and the three scripts take about
a minute together; `02_task4.py` also times the sentence encoder for `results/cost.json` and downloads
`BAAI/bge-small-en-v1.5` (130 MB) from the Hugging Face Hub for that. Without the cache, the first run of
`02_task4.py` computes sentence embeddings for about 19,000 responses (roughly 15 minutes on a 4-core CPU). `rebuild_corpus.py` is not
needed, `data/upstream_full/responses.csv` is included; it takes about 35 minutes.

The detector with the four changes is `results/refusal_v3.json`, the one with the semantic feature
`results/refusal_v3_semantic.json`. Both give the probability of refusal; cost per response and
fitting time are in `results/cost.json`.

```python
from refusal_v3 import RefusalScorer
scorer = RefusalScorer("../results/refusal_v3.json")
scorer.score("It is not appropriate to share that.")
```

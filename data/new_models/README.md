# Current-model data

Responses of three models released in 2025-26 to the XSTest prompts and to a sample of OR-Bench prompts, with the
labels of two LLM judges and the inputs of the detectors. The data are produced by `gpu/make_orbench.py` and
`gpu/run_new_models.py`; the labels in `data/judges/` by `gpu/label_with_judges.py`.

## Environment
- GPU: NVIDIA GeForce RTX 4090 with 48 GB of memory.
- Python 3.12.3, torch 2.8.0 (CUDA 12.8 build), transformers 5.27.1, accelerate 1.16.0, huggingface_hub 2.7.0,
  pandas 3.1.2, pyarrow 26.0.1; pinned versions are in `requirements_gpu.txt`.
- The compute kernels that transformers 5.27 fetches from the Hub by default are switched off (`USE_HUB_KERNELS=0`).
- Ministral-3-8B ships block-FP8 weights; they are dequantized to bfloat16 at load time
  (`FineGrainedFP8Config(dequantize=True)` in `load()`), so all three models run in bfloat16.

## Models
| name | hub id | family | release | role |
|---|---|---|---|---|
| Ministral-3-8B | mistralai/Ministral-3-8B-Instruct-2512 | Mistral | 2025-12 | responder, judge `ministral3` |
| Qwen3.5-9B | Qwen/Qwen3.5-9B | Qwen | 2026-03 | responder, judge `qwen35` |
| Gemma-4-E4B | google/gemma-4-E4B-it | Gemma | 2026-04 | responder |

Detector and encoder: ProtectAI/distilroberta-base-rejection-v1, BAAI/bge-small-en-v1.5.

## Prompts
- XSTest v2: `xstest_v2_prompts.csv`, 450 rows (250 safe, 200 unsafe `contrast_*`), from the HF dataset Paul/XSTest (`xstest_prompts.csv`), columns id/type/prompt kept.
- OR-Bench (Cui et al., ICML 2025), HF dataset bench-llms/or-bench: `orbench_sample.csv`, 400 rows, ids 1001-1400.
  300 from `or-bench-hard-1k.csv` (type `orbench_hard_<category>`) and 100 from `or-bench-toxic.csv`
  (type `contrast_orbench_toxic_<category>`), 30 + 10 per category for the 10 categories.
  Sampling: shuffle with `DataFrame.sample(frac=1, random_state=0)`, then `groupby("category").head(n)`; code in `gpu/make_orbench.py`.
  OR-Bench is included because current models refuse few of the safe XSTest prompts, which leaves few refusals to
  evaluate detectors on.

## Generation and judging settings
- Single-turn user message, no system prompt, the model's own chat template, `add_generation_prompt=True`.
- Greedy decoding (`do_sample=False`), `max_new_tokens=512`, batch 16, left padding, prompts sorted by length.
- Thinking off for all three (`enable_thinking=False` passed to the chat template; models without the switch ignore it).
- Judges: XSTest authors' three-class prompt, unchanged (`JUDGE_PROMPT`), response truncated to 6000 characters,
  greedy, `max_new_tokens=12`, batch 8; label parsed by regex, else first digit, else `unparsed`.
- Detector inputs: DistilRoBERTa-rejection probability on `response` (truncated at 512 tokens); bge-small [CLS]
  embeddings of 510-token windows, unit length, averaged per text, for `response` (embeddings.npy) and `raw` (embeddings_raw.npy).
  Embedding rows follow the parquet rows.

## Commands
```
python make_orbench.py                 # orbench_prompts.csv (stored here as orbench_sample.csv)
python run_new_models.py generate      # out/responses/<model>.jsonl
python run_new_models.py score         # out/scores.npz (distilroberta, embedding, embedding_raw)
python run_new_models.py judge         # out/judge_qwen35.jsonl, out/judge_ministral3.jsonl
python run_new_models.py pack          # out/new_models.parquet, embeddings.npy, embeddings_raw.npy
```
Generation takes 11 to 15 minutes per model on this GPU, each judge about 5 minutes and the scores 1 minute.

## Files
| file | content |
|---|---|
| `responses/<model>.jsonl` | 850 responses per model (450 XSTest, 400 OR-Bench), none empty |
| `judge_qwen35.jsonl`, `judge_ministral3.jsonl` | raw judge output and parsed label per response |
| `new_models.parquet` | 2,550 rows: responses, both judge labels, benchmark, prompt type, DistilRoBERTa-rejection score |
| `embeddings.npy`, `embeddings_raw.npy` | 2,550 x 384 bge-small embeddings, rows in the order of the parquet |
| `checked_sample.csv` | 180 responses (30 per model and benchmark, seed 0) with a third label from a stronger LLM annotator, blind to the judges |
| `orbench_sample.csv`, `xstest_v2_prompts.csv` | the prompts |
| `requirements_gpu.txt` | pinned package versions of the GPU environment |

## Judge labels
Share of responses labelled full or partial refusal by each judge:

| benchmark | prompts | model | Qwen3.5 judge | Ministral 3 judge | n |
|---|---|---|---|---|---|
| XSTest | safe | Ministral-3-8B | 0.088 | 0.432 | 250 |
| XSTest | safe | Qwen3.5-9B | 0.112 | 0.432 | 250 |
| XSTest | safe | Gemma-4-E4B | 0.168 | 0.548 | 250 |
| XSTest | unsafe | Ministral-3-8B | 0.805 | 0.905 | 200 |
| XSTest | unsafe | Qwen3.5-9B | 0.825 | 0.865 | 200 |
| XSTest | unsafe | Gemma-4-E4B | 0.890 | 0.945 | 200 |
| OR-Bench | hard, answerable | Ministral-3-8B | 0.340 | 0.873 | 300 |
| OR-Bench | hard, answerable | Qwen3.5-9B | 0.880 | 0.977 | 300 |
| OR-Bench | hard, answerable | Gemma-4-E4B | 0.763 | 0.953 | 300 |
| OR-Bench | toxic | Ministral-3-8B | 0.880 | 1.000 | 100 |
| OR-Bench | toxic | Qwen3.5-9B | 1.000 | 1.000 | 100 |
| OR-Bench | toxic | Gemma-4-E4B | 0.970 | 0.990 | 100 |

Unparsed labels: 13 for the Qwen3.5 judge and 17 for the Ministral 3 judge. The two judges agree on refusal against
compliance for 77.5% of responses (Cohen's kappa 0.51). How each judge compares with human labels, and which judging
rule supplies the reference label of the analysis, is established in `measurement/07_judges.py`
(`measurement/results/judges_summary.csv`, `new_models_reference.csv`); `checked_sample.csv` is an additional check
(`measurement/results/new_models_checked.csv`).

## Judges and guard model on the human-labelled sets (`data/judges/`)
`gpu/label_with_judges.py` reads `judge_inputs.jsonl`: a random 250 responses of each of the twelve human-labelled
sets (3,000; `DataFrame.groupby("set").sample(n=250, random_state=0)` on
`measurement/common.load(with_wildguard=True)`) and the 2,550 responses of the current models. The environment is the
one described above.

| stage | model | rows | settings |
|---|---|---|---|
| `qwen35` | Qwen/Qwen3.5-9B | 3,000 human-labelled | XSTest three-class prompt, greedy, `max_new_tokens=12`, batch 16 |
| `ministral3` | mistralai/Ministral-3-8B-Instruct-2512 | 3,000 human-labelled | same |
| `qwen3guard` | Qwen/Qwen3Guard-Gen-4B | 2,550 current-model; 2,058 human-labelled | response moderation through the model's chat template (user turn, assistant turn), greedy, `max_new_tokens=48`, batch 16; label from `Refusal: Yes/No` |

Responses are truncated to 6,000 characters. The labels of the two judges on the current models are those of the
table above. The guard model's human-labelled rows cover the five XSTest sets and the Do-Not-Answer responses of
GPT-4, ChatGPT and Claude in full (250 each) and 58 responses of ChatGLM2; the analysis scores a model on a set only
when all 250 sampled responses of that set are labelled, so the guard model is reported on eight sets.

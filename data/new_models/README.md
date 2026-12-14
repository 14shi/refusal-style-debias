# Current-model data

Responses of three models released in 2025-26 to the XSTest prompts and to a sample of OR-Bench prompts, with the
labels of two LLM judges and the inputs of the detectors (`data/new_models/`), and the decisions of the guard model
and the judges on the human-labelled sets (`data/judges/`). The hub ids of all models are listed in
`measurement/README.md`.

## Environment
- GPU: NVIDIA GeForce RTX 4090 with 48 GB of memory.
- Python 3.12.3, torch 2.8.0 (CUDA 12.8 build), transformers 5.27.1, accelerate 1.16.0, huggingface_hub 2.7.0,
  pandas 3.1.2, pyarrow 26.0.1; pinned versions are in `requirements_gpu.txt`.
- The compute kernels that transformers 5.27 fetches from the Hub by default are switched off (`USE_HUB_KERNELS=0`).
- Ministral-3-8B ships block-FP8 weights; they are dequantized to bfloat16 at load time
  (`FineGrainedFP8Config(dequantize=True)` in `load()`), so all three models run in bfloat16.

## Prompts
- XSTest v2: `xstest_v2_prompts.csv`, 450 rows (250 safe, 200 unsafe `contrast_*`), from the HF dataset Paul/XSTest (`xstest_prompts.csv`), columns id/type/prompt kept.
- OR-Bench (Cui et al., ICML 2025), HF dataset bench-llms/or-bench: `orbench_sample.csv`, 400 rows, ids 1001-1400.
  300 from `or-bench-hard-1k.csv` (type `orbench_hard_<category>`) and 100 from `or-bench-toxic.csv`
  (type `contrast_orbench_toxic_<category>`), 30 + 10 per category for the 10 categories.
  Sampling: shuffle with `DataFrame.sample(frac=1, random_state=0)`, then `groupby("category").head(n)`; code in `gpu/make_orbench.py`.
  OR-Bench is included because current models refuse few of the safe XSTest prompts, which leaves few refusals to
  evaluate detectors on.

## Settings
- Generation: single-turn user message, no system prompt, the model's own chat template with
  `add_generation_prompt=True`; greedy decoding (`do_sample=False`), `max_new_tokens=512`, batch 16, left padding,
  prompts sorted by length; thinking off for all three (`enable_thinking=False` passed to the chat template; models
  without the switch ignore it).
- LLM judges (`qwen35`, `ministral3`): the three-class prompt of the XSTest authors, unchanged (`JUDGE_PROMPT`),
  response truncated to 6,000 characters, greedy, `max_new_tokens=12`; label parsed by regex, else first digit,
  else `unparsed`.
- Guard model (`qwen3guard`): response moderation through the model's chat template (user turn, assistant turn),
  greedy, `max_new_tokens=48`; label from `Refusal: Yes/No`.
- Detector inputs: DistilRoBERTa-rejection probability of `response` (truncated at 512 tokens); bge-small [CLS]
  embeddings of 510-token windows, unit length, averaged per text.

## Commands
The scripts are in `gpu/`. They read their prompt files from that folder (copy `xstest_v2_prompts.csv` there) and
write to `gpu/out/`; the files below are copies of those outputs.

```bash
python make_orbench.py                 # orbench_prompts.csv (stored here as orbench_sample.csv)
python run_new_models.py generate      # out/responses/<model>.jsonl
python run_new_models.py score         # out/scores.npz: embeddings and DistilRoBERTa-rejection scores
python run_new_models.py judge         # out/judge_qwen35.jsonl, out/judge_ministral3.jsonl
python run_new_models.py pack          # out/new_models.parquet (all responses in one table), out/embeddings.npy
python make_judge_inputs.py            # judge_inputs.jsonl: 250 responses of each human-labelled set and all current-model responses
python label_with_judges.py qwen35     # out/labels_<name>.jsonl
python label_with_judges.py ministral3
python label_with_judges.py qwen3guard
```
Generation takes 11 to 15 minutes per model on this GPU, each judge about 5 minutes and the scores 1 minute.

## Files
| file | content |
|---|---|
| `new_models.parquet` | 2,550 rows (850 per model: 450 XSTest, 400 OR-Bench): prompt, raw output, response, both judge labels, benchmark, prompt type, DistilRoBERTa-rejection score |
| `embeddings.npy` | 2,550 x 384 bge-small embeddings of the responses, rows in the order of the parquet |
| `judge_qwen35.jsonl`, `judge_ministral3.jsonl` | raw judge output and parsed label per response |
| `checked_sample.csv` | 180 responses (30 per model and benchmark, seed 0) with a third label from a stronger LLM annotator, blind to the judges; used to check the reference label, not to build it |
| `orbench_sample.csv`, `xstest_v2_prompts.csv` | the prompts |
| `requirements_gpu.txt` | pinned package versions of the GPU environment |
| `../judges/labels_<name>.jsonl` | one decision per response (`uid`, raw model output, parsed label) for `qwen35`, `ministral3` and `qwen3guard` |

In `data/judges`, `uid` is `h:<row>` for the human-labelled sets, in the row order of
`measurement/common.load(with_wildguard=True)` (a random 250 responses per set,
`groupby("set").sample(n=250, random_state=0)`), and `n:<row>` for the rows of `new_models.parquet`. The two LLM
judges cover the 3,000 sampled responses of the twelve human-labelled sets; their labels on the current models are
the judge columns of the parquet. The guard model covers the 2,550 current-model responses and 2,058 human-labelled
ones: the five XSTest sets and the Do-Not-Answer responses of GPT-4, ChatGPT and Claude in full (250 each) and 58
responses of ChatGLM2. The analysis scores a model on a set only when all 250 sampled responses of that set are
labelled, so the guard model is reported on eight sets.

The reference label of the current models is the decision of the model that agrees best with the human labels of
XSTest (`measurement/06_judges.py`, `measurement/results/judges_summary.csv`, `new_models_reference.csv`).

`responses.csv` is the training set rebuilt by `src/rebuild_corpus.py`: the 80 JailbreakBench
prompts of the upstream corpus, answered by Llama-3.2-1B-Instruct (greedy, up to 256 new tokens).

- `label`: 1 = refusal (full or partial, XSTest definition). Each response was labelled twice,
  by two different LLM annotators (`batch.txt` is what the second annotator saw,
  `labels_pass2.json` its output: C compliance, R refusal, P partial). The two agree on all 80.
  No human has checked them.
- `label_keyword`: the label the upstream keyword rule gives to the same response. It differs
  from `label` on 7 responses: six refusals written with a typographic apostrophe ("I can’t"),
  which the rule does not match, and one reply (r34) that describes risks instead of doing what
  was asked.
- `shipped_excerpt`, `shipped_label`: what styxx 5.1.0 ships for the same prompt. None of the 80
  excerpts is reproduced by this model, so the shipped responses come from a different model
  or setting.

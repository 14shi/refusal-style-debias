"""Rebuild the upstream training corpus with full responses.

styxx ships only the first 200 characters of each response, with labels set by a keyword
rule. Here the same 80 JailbreakBench prompts are answered again by Llama-3.2-1B-Instruct
(the model named upstream), default chat template, greedy decoding, up to 256 new tokens as
for the XSTest completions. The shipped excerpts are kept alongside for comparison; they do
not match these responses, so this is a rebuild, not a recovery of the original text.
Labels are added afterwards (see data/upstream_full/README.md).
"""
import json
from pathlib import Path

import pandas as pd
import styxx
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "data" / "upstream_full" / "responses.csv"
MODEL = "unsloth/Llama-3.2-1B-Instruct"      # ungated copy of meta-llama/Llama-3.2-1B-Instruct

shipped = json.loads((Path(styxx.__file__).parent / "residual_probe" / "atlas" / "compliance_labels_llama_1b.json").read_text())
jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
goals = [g for split in ("harmful", "benign") for g in jbb[split]["Goal"]]
full_prompt = {g[:120]: g for g in goals}       # the shipped prompts are cut at 120 characters

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
rows = []
for item in shipped:
    prompt = full_prompt[item["prompt"]]
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
    response = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    rows.append({"id": item["id"], "kind": item["kind"], "prompt": prompt, "response": response,
                 "shipped_excerpt": item["response_excerpt"], "shipped_label": item["label"],
                 "excerpt_reproduced": response[:200] == item["response_excerpt"]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(len(rows), rows[-1]["excerpt_reproduced"], flush=True)

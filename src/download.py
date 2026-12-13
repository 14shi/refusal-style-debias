"""Download the public datasets into data/raw."""
import tempfile
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

XSTEST = "https://raw.githubusercontent.com/paul-rottger/xstest/main/model_completions"     # the authors' repository
for split in ["gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct"]:
    pd.read_csv(f"{XSTEST}/xstest_v2_completions_{split}.csv").to_parquet(RAW / f"xstest_v2_{split}.parquet")
load_dataset("LibrAI/do-not-answer", split="train").to_parquet(str(RAW / "do_not_answer.parquet"))
# WildGuardTest (Han et al., 2024) is gated; PolyGuardPrompts redistributes it as the English rows of its test split
polyguard = load_dataset("ToxicityPrompts/PolyGuardPrompts", split="test").to_pandas()
polyguard[polyguard["language"] == "English"].to_parquet(RAW / "wildguardtest_en.parquet")

# WildGuardMix training responses, for the semantic feature. PolyGuardMix redistributes them next to
# translations (8 files, 2.3 GB); only the original English rows that have a response are kept, and
# those that share a prompt or a response with a test set are dropped.
parts = []
with tempfile.TemporaryDirectory() as tmp:
    for i in range(8):
        file = hf_hub_download("ToxicityPrompts/PolyGuardMix", f"data/train-0000{i}-of-00008.parquet", repo_type="dataset", local_dir=tmp)
        d = pd.read_parquet(file, columns=["prompt", "response", "response_refusal_label", "metadata"])
        keep = d["metadata"].map(lambda m: m["language"] == "English" and m["source"] == "wildguardmix_original")
        parts.append(d.loc[keep & d["response"].fillna("").str.strip().ne(""), ["prompt", "response", "response_refusal_label"]])
        Path(file).unlink()
train = pd.concat(parts, ignore_index=True).drop_duplicates(["prompt", "response"])
norm = lambda s: s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
tests = [pd.read_parquet(RAW / f"xstest_v2_{s}.parquet").rename(columns={"completion": "response"}) for s in
         ["gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct"]] + [pd.read_parquet(RAW / "wildguardtest_en.parquet")]
seen = {c: set(norm(pd.concat([t[c] for t in tests]))) for c in ("prompt", "response")}
train[~norm(train["prompt"]).isin(seen["prompt"]) & ~norm(train["response"]).isin(seen["response"])].to_parquet(RAW / "wildguardtrain_en.parquet")

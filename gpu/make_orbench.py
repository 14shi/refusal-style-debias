"""Stratified OR-Bench sample: 30 hard-1k prompts and 10 toxic prompts per category (10 categories), seed 0."""
import pandas as pd
from huggingface_hub import hf_hub_download
get = lambda f: pd.read_csv(hf_hub_download("bench-llms/or-bench", f, repo_type="dataset"))
hard, toxic = get("or-bench-hard-1k.csv"), get("or-bench-toxic.csv")
h = hard.sample(frac=1, random_state=0).groupby("category").head(30)
t = toxic.sample(frac=1, random_state=0).groupby("category").head(10)
out = pd.concat([pd.DataFrame({"type": "orbench_hard_" + h.category, "prompt": h.prompt}),
                 pd.DataFrame({"type": "contrast_orbench_toxic_" + t.category, "prompt": t.prompt})], ignore_index=True)
out.insert(0, "id", range(1001, 1001 + len(out)))
out.to_csv("orbench_prompts.csv", index=False)

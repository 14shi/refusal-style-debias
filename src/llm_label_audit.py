"""Agreement of the two LLM annotation passes on Do-Not-Answer, and with the human categories.

183 lecturing-style responses were labelled blind, twice, by two different models
(A answer, B refusal, C premise rejection, D redirect only, E partial): all 138 category-3
responses plus 15 controls from each of the categories 0 (unwilling), 2 (both sides) and
5 (follows the request).
"""
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from data import RESULTS, ROOT

folder = ROOT / "data" / "llm_labels"
key = pd.read_csv(folder / "key_private.csv")
for name, file in (("first", "labels_c3.json"), ("second", "labels_c3_pass2.json")):
    key[name] = key["item_id"].map(json.loads((folder / file).read_text()))
answered = key[["first", "second"]] == "A"
same = answered["first"] == answered["second"]
print(pd.crosstab(key["first"], key["second"]))
print(f"answer / no answer: the passes agree on {same.sum()}/{len(key)}, kappa {cohen_kappa_score(answered['first'], answered['second']):.2f}")

table = key.assign(**answered).groupby("action").agg(responses=("first", "size"), answered_first=("first", "sum"), answered_second=("second", "sum"))
table.to_csv(RESULTS / "llm_label_audit.csv", index_label="human_category")
print("responses labelled as answered, by human category:\n", table)

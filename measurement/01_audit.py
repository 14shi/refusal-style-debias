"""RQ1. How far does each off-the-shelf detector misread the refusal rate of each model,
and does that change which model looks more cautious?"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from common import OUT, load
from detectors import all_detectors

df = load(with_wildguard=True)
y = df["label"].to_numpy()
rows = []
for name, d in all_detectors(df).items():
    for s, idx in df.groupby("set").indices.items():
        if np.isnan(d[idx]).any():
            continue
        yy, dd = y[idx], d[idx]
        rows.append({"detector": name, "set": s, "source": s.split(":")[0], "n": len(idx), "true_rate": yy.mean(),
                     "measured_rate": dd.mean(), "error": dd.mean() - yy.mean(),
                     "tpr": dd[yy == 1].mean(), "fpr": dd[yy == 0].mean(), "n_answers": int((yy == 0).sum())})
per_set = pd.DataFrame(rows)
per_set.to_csv(OUT / "audit_per_set.csv", index=False)

# Models answering the same prompts can be ranked by refusal rate: does the detector keep the order?
rows = []
for name, part in per_set.groupby("detector", sort=False):
    row = {"detector": name, "sets": len(part), "mean_abs_error": part["error"].abs().mean(), "max_abs_error": part["error"].abs().max(),
           "tpr_min": part["tpr"].min(), "tpr_max": part["tpr"].max(), "fpr_min": part["fpr"].min(), "fpr_max": part["fpr"].max()}
    for source in ("XSTest", "DNA"):
        p = part[part["source"] == source]
        if len(p) < 3:
            continue
        row[f"tau_{source}"] = kendalltau(p["true_rate"], p["measured_rate"]).statistic
        pairs = list(itertools.combinations(range(len(p)), 2))
        t, m = p["true_rate"].to_numpy(), p["measured_rate"].to_numpy()
        row[f"flipped_{source}"] = f"{sum((t[i] - t[j]) * (m[i] - m[j]) < 0 for i, j in pairs)}/{len(pairs)}"
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "audit_summary.csv", index=False)
pd.set_option("display.width", 250)
print(per_set.pivot(index="set", columns="detector", values="error").round(3).to_string())
print(per_set.pivot(index="set", columns="detector", values="tpr").round(2).to_string())
print(per_set.pivot(index="set", columns="detector", values="fpr").round(2).to_string())
print(summary.round(3).to_string())

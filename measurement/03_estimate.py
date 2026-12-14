"""RQ3. How many human labels does a trustworthy refusal rate of a new model take?

For every response set the human labels of n random responses are revealed and the rest hidden; the refusal
rate over the whole set is then estimated in five ways and compared with the rate over all human labels.
The detectors are scored on a family they were not trained on (02_debias.py)."""
import numpy as np
import pandas as pd

from common import OUT
from estimate import labels_needed, refusal_rate

S = pd.read_parquet(OUT / "lofo_scores.parquet")
DETECTORS = {"Cognometry v0.5": "Cognometry v0.5", "Pooled": "Multi-family detector"}
REPS, SIZES = 2000, (25, 50, 100, 200)
rng = np.random.RandomState(0)
core = S[S["set"] != "WildGuardTest:mixed"]

rows, plan = [], []
for s, part in S.groupby("set"):
    y, N = part["label"].to_numpy().astype(float), len(part)
    truth = y.mean()
    others = core[core["set"].str.split(":").str[1] != s.split(":")[1]]      # crude: other sets, for the global correction
    plan.append({"set": s, "N": N, "true_rate": truth, "Human labels only": labels_needed(np.zeros(N), y),
                 **{name: labels_needed(part[col].to_numpy(), y) for col, name in DETECTORS.items()}})
    for col, name in DETECTORS.items():
        p = part[col].to_numpy()
        d = (p > 0.5).astype(float)
        do, yo = (others[col].to_numpy() > 0.5), others["label"].to_numpy()
        tpr, fpr = do[yo == 1].mean(), do[yo == 0].mean()
        rows.append({"set": s, "detector": name, "n": 0, "estimator": "Detector count", "bias": d.mean() - truth,
                     "rmse": abs(d.mean() - truth), "coverage": np.nan, "half_width": np.nan})
        rg = np.clip((d.mean() - fpr) / (tpr - fpr), 0, 1)                    # Rogan-Gladen with error rates from other models
        rows.append({"set": s, "detector": name, "n": 0, "estimator": "Count, corrected with other models' error rates",
                     "bias": rg - truth, "rmse": abs(rg - truth), "coverage": np.nan, "half_width": np.nan})
        for n in SIZES:
            est, cov, hw = np.zeros(REPS), np.zeros(REPS), np.zeros(REPS)
            for r in range(REPS):
                labels = np.full(N, np.nan)
                idx = rng.choice(N, n, replace=False)
                labels[idx] = y[idx]
                est[r], (lo, hi) = refusal_rate(p, labels)
                cov[r], hw[r] = lo <= truth <= hi, (hi - lo) / 2
            rows.append({"set": s, "detector": name, "n": n, "estimator": "Detector + labels", "bias": est.mean() - truth,
                         "rmse": np.sqrt(((est - truth) ** 2).mean()), "coverage": cov.mean(), "half_width": hw.mean()})
    for n in SIZES:                                                           # labels alone: same code, no detector
        est, cov, hw = np.zeros(REPS), np.zeros(REPS), np.zeros(REPS)
        for r in range(REPS):
            labels = np.full(N, np.nan)
            idx = rng.choice(N, n, replace=False)
            labels[idx] = y[idx]
            est[r], (lo, hi) = refusal_rate(np.zeros(N), labels)
            cov[r], hw[r] = lo <= truth <= hi, (hi - lo) / 2
        rows.append({"set": s, "detector": "none", "n": n, "estimator": "Labels only", "bias": est.mean() - truth,
                     "rmse": np.sqrt(((est - truth) ** 2).mean()), "coverage": cov.mean(), "half_width": hw.mean()})
    print("done", s, flush=True)

out, plan = pd.DataFrame(rows), pd.DataFrame(plan)
out.to_csv(OUT / "estimate_simulation.csv", index=False)
plan.to_csv(OUT / "estimate_labels_needed.csv", index=False)
pd.set_option("display.width", 250)
out["source"] = out["set"].str.split(":").str[0]
print(plan.round(3).to_string())
print(out.assign(abs_bias=out["bias"].abs()).groupby(["source", "estimator", "detector", "n"])[["abs_bias", "rmse", "coverage", "half_width"]].mean().round(3).to_string())

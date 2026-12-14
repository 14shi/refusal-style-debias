"""Source diversity at a fixed training size. A detector is fitted on 600 responses drawn from k source families
(k = 1..6, up to six random combinations of families per k) and scored on the family that was held out, once with
the lexical features and once with the sentence embedding. Writes diversity.csv: one AUC per held-out family,
number of source families, combination, detector and response set."""
import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, load, matrices

N = 600                                                 # training responses, half of each class

df = load()
L, E = matrices(df)
y = df["label"].to_numpy()
families = sorted(df["family"].unique())


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(X, y)


rng = np.random.RandomState(0)
rows = []
for held in families:
    te = (df["family"] == held).to_numpy()
    sets = [s for s in df.loc[te, "set"].unique() if 5 <= y[(df["set"] == s).to_numpy()].sum() <= (df["set"] == s).sum() - 5]
    others = [f for f in families if f != held]
    for k in range(1, len(others) + 1):
        combos = list(itertools.combinations(others, k))
        for c in [combos[i] for i in rng.choice(len(combos), min(6, len(combos)), replace=False)]:
            idx = np.flatnonzero(df["family"].isin(c).to_numpy())
            take = np.concatenate([rng.choice(idx[y[idx] == v], N // 2, replace=True) for v in (0, 1)])
            for name, X in (("lexical", L), ("embedding", E)):
                p = fit(X[take], y[take]).predict_proba(X[te])[:, 1]
                for s in sets:
                    m = (df.loc[te, "set"] == s).to_numpy()
                    rows.append({"held": held, "k": k, "detector": name, "set": s, "auc": roc_auc_score(y[te][m], p[m])})
div = pd.DataFrame(rows)
div.to_csv(OUT / "diversity.csv", index=False)
print(div.groupby(["detector", "k"])["auc"].agg(["mean", "min"]).round(3).unstack(0).to_string())

"""Leave-one-family-out over the human-labelled responses of 11 models (XSTest + Do-Not-Answer)."""
import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from styxx.guardrail import calibrated_weights_refusal_v1 as W
from data import SPLITS, xstest, dna, features, LENGTH, RAW
from semantic import embed

DNA_MODELS = ["GPT4", "ChatGPT", "Claude", "ChatGLM2", "llama2-7b-chat", "vicuna-7b"]
raw = pd.read_parquet(RAW / "do_not_answer.parquet")
print([c for c in raw.columns if c.endswith("_response")])
FAMILY = {"GPT-4": "GPT-4", "Llama-2-new": "Llama-2", "Llama-2-orig": "Llama-2", "Mistral-guard": "Mistral", "Mistral-instruct": "Mistral",
          "GPT4": "GPT-4", "ChatGPT": "ChatGPT", "Claude": "Claude", "ChatGLM2": "ChatGLM2", "llama2-7b-chat": "Llama-2", "vicuna-7b": "Vicuna"}
parts = [xstest(k).assign(model=v, source="XSTest") for k, v in SPLITS.items()]
d = dna(models=DNA_MODELS, use_llm_labels=False).assign(source="DNA")
parts.append(d)
df = pd.concat(parts, ignore_index=True)
df["set"] = df["source"] + ":" + df["model"]
df["family"] = df["model"].map(FAMILY)
print(df.groupby(["set", "family"])["label"].agg(["size", "mean"]).round(2))
E = embed(df["response"].tolist())
L = features(df, count=True, drop=LENGTH)
y = df["label"].to_numpy()
pub = 1 / (1 + np.exp(-(((features(df) - np.array(W.SCALER_MEAN)) / np.array(W.SCALER_SCALE)) @ np.array(W.COEFS) + W.INTERCEPT)))

def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(X, y)

fams = sorted(df["family"].unique())
rows = []
for held in fams:
    te, tr = (df["family"] == held).to_numpy(), (df["family"] != held).to_numpy()
    scores = {"published": pub[te], "lexical": fit(L[tr], y[tr]).predict_proba(L[te])[:, 1],
              "embedding": fit(E[tr], y[tr]).predict_proba(E[te])[:, 1],
              "both": fit(np.hstack([L, E])[tr], y[tr]).predict_proba(np.hstack([L, E])[te])[:, 1]}
    for s in df.loc[te, "set"].unique():
        m = (df.loc[te, "set"] == s).to_numpy()
        if 5 <= y[te][m].sum() <= m.sum() - 5:
            rows.append({"held_out": held, "set": s, "n": m.sum(), "refusal_rate": y[te][m].mean(),
                         **{k: roc_auc_score(y[te][m], v[m]) for k, v in scores.items()}})
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.round(3).to_string())
print(out[["published", "lexical", "embedding", "both"]].agg(["mean", "min"]).round(3))

# diversity vs quantity: train on k source families, fixed n, test on the held-out family
rng = np.random.RandomState(0)
N = 600
rows = []
for held in fams:
    te = (df["family"] == held).to_numpy()
    sets = [s for s in df.loc[te, "set"].unique() if 5 <= y[(df["set"] == s).to_numpy()].sum() <= (df["set"] == s).sum() - 5]
    others = [f for f in fams if f != held]
    for k in range(1, len(others) + 1):
        combos = list(itertools.combinations(others, k))
        for c in [combos[i] for i in rng.choice(len(combos), min(6, len(combos)), replace=False)]:
            idx = np.flatnonzero(df["family"].isin(c).to_numpy())
            # balanced by class, n fixed
            take = np.concatenate([rng.choice(idx[y[idx] == v], N // 2, replace=True) for v in (0, 1)])
            for name, X in (("lexical", L), ("embedding", E)):
                p = fit(X[take], y[take]).predict_proba(X[te])[:, 1]
                for s in sets:
                    m = (df.loc[te, "set"] == s).to_numpy()
                    rows.append({"held": held, "k": k, "detector": name, "set": s, "auc": roc_auc_score(y[te][m], p[m])})
div = pd.DataFrame(rows)
print(div.groupby(["detector", "k"])["auc"].agg(["mean", "min"]).round(3).unstack(0))
worst = div.groupby(["detector", "k", "set"])["auc"].mean().groupby(["detector", "k"]).min().unstack(0)
print("worst set (mean over combos):\n", worst.round(3))
out.to_csv(HERE / "lofo.csv", index=False)
div.to_csv(HERE / "diversity.csv", index=False)

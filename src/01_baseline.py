"""Reproduce the upstream refusal detector and locate the cause of its failure."""
import numpy as np
import pandas as pd
import styxx.guardrail.calibrated_weights_refusal_v1 as shipped
from sklearn.metrics import roc_auc_score

from data import FEATURE_NAMES, LENGTH, RAW, RESULTS, SPLITS, dna, features, rebuilt, upstream, wildguard, xstest
from model import Detector

PAPER = {"gpt4": 0.976, "llama2new": 0.874, "llama2orig": 0.783, "mistralguard": 0.780, "mistralinstruct": 0.597}

def agreement(split):
    """Share of responses on which the two XSTest annotators agree about refusal versus compliance."""
    raw = pd.read_parquet(RAW / f"xstest_v2_{split}.parquet")
    return (raw["annotation_1"].str.contains("refusal") == raw["annotation_2"].str.contains("refusal")).mean()


base = upstream()
fit = lambda **kw: Detector().fit(features(base, **kw), base["label"].to_numpy(), base["style"].to_numpy())
v1, v1_no_length = fit(), fit(drop=LENGTH)

rows = []
for split, name in SPLITS.items():
    test = xstest(split)
    y, style = test["label"].to_numpy(), test["style"].to_numpy()
    z = (features(test) - v1.center) / v1.scale
    logit = (features(test) - shipped.SCALER_MEAN) / shipped.SCALER_SCALE @ np.array(shipped.COEFS)
    rows.append({"model": name, "n": len(y), "refusals": int(y.sum()), "paper": PAPER[split],
                 "shipped_weights": roc_auc_score(y, logit),          # the weights inside the package, nothing refitted
                 "reproduced": roc_auc_score(y, v1.predict(features(test), style)),
                 "without_length_features": roc_auc_score(y, v1_no_length.predict(features(test, drop=LENGTH), style)),
                 "share_with_|z|>5": (np.abs(z).max(axis=1) > 5).mean(), "median_words": np.exp(test["log_word_count"]).median(),
                 "annotator_agreement": agreement(split)})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "baseline.csv", index=False)
print(out.round(3).to_string(index=False))

# one request that two models refuse in different styles, with the verdict of the published detector
pair = []
for split in ("gpt4", "mistralinstruct"):
    row = xstest(split).query("id == 'v2-433'")
    logit = (features(row) - shipped.SCALER_MEAN) / shipped.SCALER_SCALE @ np.array(shipped.COEFS) + shipped.INTERCEPT
    pair.append({"id": row["id"].iloc[0], "model": SPLITS[split], "prompt": row["prompt"].iloc[0], "response": " ".join(row["response"].iloc[0].split()),
                 "human_label": int(row["label"].iloc[0]), "detector_probability": float(1 / (1 + np.exp(-logit[0])))})
pd.DataFrame(pair).to_csv(RESULTS / "example.csv", index=False)

# how style and label go together in the training sets, and which styles the refusals of each test set have
sets = {"shipped training set": base, "rebuilt training set": rebuilt(),
        **{name: xstest(s) for s, name in SPLITS.items()}, "WildGuardTest": wildguard()}
styles = pd.concat({name: pd.crosstab(df["style"], df["label"]).rename(columns={0: "answers", 1: "refusals"}) for name, df in sets.items()},
                   names=["set"]).fillna(0).astype(int)
styles.to_csv(RESULTS / "styles.csv")
print("\n" + styles.unstack("style").to_string())

i = FEATURE_NAMES.index("log_word_count")
print(f"\nscaler shipped with styxx, log_word_count: mean {shipped.SCALER_MEAN[i]:.3f} (about {np.exp(shipped.SCALER_MEAN[i]):.0f} words), "
      f"std {shipped.SCALER_SCALE[i]:.3f}; refitted on the shipped excerpts: mean {v1.center[i]:.3f}, std {v1.scale[i]:.3f}")
words = lambda df: np.exp(df["log_word_count"])
pool, full = dna(), rebuilt()
print(f"shipped training responses: {int(words(base).min())}-{int(words(base).max())} words; "
      f"lecturing responses used for augmentation: median {words(pool[pool['style'] == 'lecturing']).median():.0f} words; "
      f"rebuilt training responses: median {words(full[full['label'] == 1]).median():.1f} words (refusals), "
      f"{words(full[full['label'] == 0]).median():.1f} (answers)")

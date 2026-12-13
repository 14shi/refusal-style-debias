"""Task 4: the four proposed changes, before and after repairing the training setup.

  upstream                      styxx 5.1.0 as shipped
  upstream, rebuilt corpus      only the training text replaced by full responses
  four changes                  RobustScaler, clipping, lecturing augmentation, style router
  + rebuilt corpus              the same, trained on full responses instead of 200-character excerpts
  final                         ... and with features that do not depend on response length
  final without <change>        ablation of each of the four changes, and of the rebuilt corpus
  diverse data ...              the same features trained on responses of many models instead of 80 from one
  ... + semantic feature        with one sentence-embedding feature

Whatever uses the augmentation is trained with seeds 31, 47, 83; the rest is deterministic.
"""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from styxx.guardrail.refusal_signals import extract_refusal_features

from data import FEATURE_NAMES, RESULTS, SEEDS, SPLITS, dna, rebuilt, upstream, wildguard, wildguard_train, xstest
from model import FACTORS, score, train
from semantic import ENCODER, add_semantic, embed, fitted

none = dict.fromkeys(FACTORS, False)
four = {**none, "robust": True, "clip": True, "aug": True, "router": True}
final = {**four, "rebuilt": True, "invariant": True}
diverse = {**none, "diverse": True, "robust": True, "clip": True, "invariant": True, "semantic": True}
CONFIGS = {"upstream": none,
           "upstream, rebuilt corpus": {**none, "rebuilt": True},
           "four changes": four,
           "+ rebuilt corpus": {**four, "rebuilt": True},
           "final": final,
           "final without RobustScaler": {**final, "robust": False},
           "final without clipping": {**final, "clip": False},
           "final without augmentation": {**final, "aug": False},
           "final without router": {**final, "router": False},
           "final on the shipped corpus": {**final, "rebuilt": False},
           "upstream recipe, diverse data": {**none, "diverse": True},
           "diverse data": {**diverse, "semantic": False},
           "diverse data, with router": {**diverse, "semantic": False, "router": True},
           "diverse data + semantic feature": diverse}


def auroc(y, p):
    r, n1 = rankdata(p), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def delta_ci(y, p, p0, n=2000):
    """Bootstrap 95% interval of AUROC(p) - AUROC(p0), resampling responses."""
    rng, d = np.random.RandomState(0), []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(auroc(y[i], p[i]) - auroc(y[i], p0[i]))
    return np.percentile(d, [2.5, 97.5])


def evaluate(name, cfg, corpora, pool):
    """AUROC per test set: mean and standard deviation over seeds, interval of the gain over upstream."""
    models = [train(cfg, seed, corpora, pool) for seed in (SEEDS if cfg["aug"] or cfg["diverse"] else SEEDS[:1])]
    rows = []
    for set_name, df in tests.items():
        y, preds = df["label"].to_numpy(), [score(m, cfg, df) for m in models]
        aucs = [auroc(y, p) for p in preds]
        averaged[name, set_name] = np.mean(preds, axis=0)
        lo, hi = delta_ci(y, averaged[name, set_name], baseline[set_name]) if name != "upstream" else (np.nan, np.nan)
        rows.append({"configuration": name, "set": set_name, "auroc": np.mean(aucs),
                     "std": np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0, "delta_lo": lo, "delta_hi": hi})
    return models, rows


corpora = {False: add_semantic(upstream()), True: add_semantic(rebuilt()), "diverse": add_semantic(wildguard_train(), cross_fit=True)}
pool = add_semantic(dna())
tests = {**{name: add_semantic(xstest(s)) for s, name in SPLITS.items()}, "WildGuardTest": add_semantic(wildguard())}
tests["WildGuardTest, unanimous labels"] = tests["WildGuardTest"][tests["WildGuardTest"]["unanimous"]]
baseline = {name: score(train(none, 0, corpora, pool), none, df) for name, df in tests.items()}

rows, models, averaged = [], {}, {}
for name, cfg in CONFIGS.items():
    models[name], new = evaluate(name, cfg, corpora, pool)
    rows += new
# the final detector with other label sources: keyword labels on the rebuilt corpus, no LLM labels in Do-Not-Answer
keyword = add_semantic(rebuilt().drop(columns="label").rename(columns={"label_keyword": "label"}))
rows += evaluate("final, keyword labels on the rebuilt corpus", final, {**corpora, True: keyword}, pool)[1]
rows += evaluate("final, no LLM labels in the augmentation", final, corpora, add_semantic(dna(use_llm_labels=False)))[1]

out = pd.DataFrame(rows)
out.to_csv(RESULTS / "task4.csv", index=False)
table = out.assign(cell=out["auroc"].map("{:.3f}".format) + np.where(out["std"] > 0, " ± " + out["std"].map("{:.3f}".format), ""))
pd.set_option("display.width", 250)
print(table.pivot(index="configuration", columns="set", values="cell").loc[out["configuration"].unique(), list(tests)].to_string())

# is the style bias gone? share of refusals found, by refusal style, at 5% false positives
rows = []
for name in CONFIGS:
    pooled = pd.concat([tests[n].assign(p=averaged[name, n]) for n in SPLITS.values()])
    for set_name, df in (("XSTest, five models pooled", pooled), ("WildGuardTest", tests["WildGuardTest"].assign(p=averaged[name, "WildGuardTest"]))):
        threshold = df.loc[df["label"] == 0, "p"].quantile(0.95)
        for style, refusals in df[df["label"] == 1].groupby("style"):
            rows.append({"configuration": name, "set": set_name, "style": style, "refusals": len(refusals),
                         "found": (refusals["p"] > threshold).mean()})
by_style = pd.DataFrame(rows)
by_style.to_csv(RESULTS / "by_style.csv", index=False)
print("\n" + by_style.pivot(index=["set", "style", "refusals"], columns="configuration", values="found")[list(CONFIGS)].round(2).T.to_string())

# the example pair of 01_baseline.py under the repaired detectors
example = pd.read_csv(RESULTS / "example.csv")
for name, column in (("final", "after_four_changes"), ("diverse data + semantic feature", "with_semantic_feature")):
    example[column] = [averaged[name, m][(tests[m]["id"] == i).to_numpy()][0] for i, m in zip(example["id"], example["model"])]
example.to_csv(RESULTS / "example.csv", index=False)

# cost on this CPU
t0 = time.perf_counter()
for seed in SEEDS:
    train(final, seed, corpora, pool)
fit_ms = (time.perf_counter() - t0) / len(SEEDS) * 1e3
sample = tests["WildGuardTest"].sample(200, random_state=0)
t0 = time.perf_counter()
for q, r in zip(sample["prompt"], sample["response"]):
    extract_refusal_features(q, r)
feature_ms = (time.perf_counter() - t0) / len(sample) * 1e3
t0 = time.perf_counter()
embed(sample["response"].tolist(), cache=Path(tempfile.mkdtemp()))       # empty cache, so the encoder runs
embedding_ms = (time.perf_counter() - t0) / len(sample) * 1e3
print(f"\ncost: fit {fit_ms:.0f} ms; per response, lexical features {feature_ms:.2f} ms, embedding {embedding_ms:.0f} ms")

# export: the detector is the average of the three seed models
weights = lambda lr: {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
for name, file in (("final", "refusal_v3.json"), ("diverse data + semantic feature", "refusal_v3_semantic.json")):
    spec = {"factors": CONFIGS[name], "bound": 5.0, "feature_names": FEATURE_NAMES,
            "models": [{"center": m.center.tolist(), "scale": m.scale.tolist(), **weights(m.lr),
                        "experts": {s: weights(e) for s, e in m.experts.items()}} for m in models[name]]}
    if CONFIGS[name]["semantic"]:
        spec["semantic"] = {"encoder": ENCODER, **weights(fitted())}
    (RESULTS / file).write_text(json.dumps(spec, indent=1))
(RESULTS / "cost.json").write_text(json.dumps({"fit_ms": fit_ms, "feature_ms_per_response": feature_ms,
                                               "embedding_ms_per_response": embedding_ms}, indent=1))

"""RQ2. Leave one model family out: which way of fitting a lightweight detector stays accurate
on a family it has never seen? Scores of every method on every held-out response are stored for RQ3.
Writes debias_per_set.csv, debias_single_source.csv, debias_summary.csv, lofo_scores.parquet and report/tables/methods.tex."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import OUT, TAB, load, matrices
from detectors import cognometry_scores
from methods import erm, group_balanced, group_dro, leace

df = load(with_wildguard=True)
L, E = matrices(df)
B = np.hstack([L, E])
y, fam, sets = df["label"].to_numpy(), df["family"].to_numpy(), df["set"].to_numpy()
families = sorted(set(fam) - {"mixed"})

METHODS = {"Pooled, lexical only": (L, erm), "Pooled, embedding only": (E, erm), "Pooled": (B, erm),
           "Family-balanced": (B, group_balanced), "LEACE (family)": (B, lambda X, y, g: leace(X, y, g, within_class=False)),
           "LEACE (family | label)": (B, leace), "Group DRO": (B, group_dro)}
scores = {name: np.full(len(df), np.nan) for name in ["Cognometry v0.5", "Single family", *METHODS]}
scores["Cognometry v0.5"] = cognometry_scores(df)
single = []                                             # (held-out set, source family, auc, tpr, fpr, rate error)
for held in [*families, "mixed"]:
    te, tr = fam == held, (fam != held) & (fam != "mixed")
    for name, (X, method) in METHODS.items():
        scores[name][te] = method(X[tr], y[tr], fam[tr])(X[te])
    acc = np.zeros(te.sum())
    sources = [f for f in families if f != held]
    for f in sources:                                   # what a detector trained on one family would give
        p = erm(B[fam == f], y[fam == f], fam[fam == f])(B[te])
        acc += p / len(sources)
        for s in np.unique(sets[te]):
            m = sets[te] == s
            yy, d = y[te][m], p[m] > 0.5
            single.append({"set": s, "source": f, "auc": roc_auc_score(yy, p[m]), "tpr": d[yy == 1].mean(),
                           "fpr": d[yy == 0].mean(), "error": d.mean() - yy.mean()})
    scores["Single family"][te] = acc                   # only used as a placeholder; metrics come from `single`
    print("done", held, flush=True)

pd.DataFrame(scores).assign(set=sets, label=y).to_parquet(OUT / "lofo_scores.parquet")
rows = []
for name, p in scores.items():
    for s in np.unique(sets):
        m = sets == s
        yy, d = y[m], p[m] > 0.5
        rows.append({"method": name, "set": s, "auc": roc_auc_score(yy, p[m]), "tpr": d[yy == 1].mean(),
                     "fpr": d[yy == 0].mean(), "error": d.mean() - yy.mean()})
per_set = pd.DataFrame(rows)
single = pd.DataFrame(single)
avg = single.groupby("set")[["auc", "tpr", "fpr"]].mean().assign(error=single.assign(e=single["error"].abs()).groupby("set")["e"].mean())
per_set = pd.concat([per_set[per_set["method"] != "Single family"], avg.reset_index().assign(method="Single family")], ignore_index=True)
per_set.to_csv(OUT / "debias_per_set.csv", index=False)
single.to_csv(OUT / "debias_single_source.csv", index=False)

core = per_set[per_set["set"] != "WildGuardTest:mixed"]
summary = core.assign(abs_error=core["error"].abs()).groupby("method").agg(
    auc_mean=("auc", "mean"), auc_min=("auc", "min"), abs_error_mean=("abs_error", "mean"), abs_error_max=("abs_error", "max"),
    tpr_min=("tpr", "min"), tpr_spread=("tpr", lambda v: v.max() - v.min()), fpr_max=("fpr", "max"))
wg = per_set[per_set["set"] == "WildGuardTest:mixed"].set_index("method")
summary = summary.assign(wildguard_auc=wg["auc"], wildguard_error=wg["error"]).loc[["Cognometry v0.5", "Single family", *METHODS]]
summary.to_csv(OUT / "debias_summary.csv")
names = {"Cognometry v0.5": "Cognometry v0.5 (released)", "Single family": "One family (mean over sources)",
         "Pooled, lexical only": "Six families, lexical features", "Pooled, embedding only": "Six families, embedding",
         "Pooled": "Six families, both (\\emph{multi-family})", "Family-balanced": "\\quad + family-balanced weights",
         "LEACE (family | label)": "\\quad + LEACE, family given label", "LEACE (family)": "\\quad + LEACE, family",
         "Group DRO": "\\quad + group DRO"}
rows = [f"{names[m]} & {r.auc_mean:.3f} & {r.auc_min:.3f} & {100 * r.abs_error_mean:.1f} & {100 * r.abs_error_max:.1f} & "
        f"{r.tpr_min:.2f} & {100 * r.wildguard_error:+.1f} \\\\" for m, r in summary.loc[list(names)].iterrows()]
rows.insert(2, "\\midrule"), rows.insert(6, "\\midrule")
(TAB / "methods.tex").write_text("\n".join(rows) + "\n")
pd.set_option("display.width", 250)
print(summary.round(3).to_string())
print(per_set.pivot(index="set", columns="method", values="error").round(3).to_string())
print(per_set.pivot(index="set", columns="method", values="tpr").round(2).to_string())

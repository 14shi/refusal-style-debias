"""Q4. Do detectors built on 2023 responses measure the refusals of current models?

Reads data/new_models/ (responses of three recent open-weight models to XSTest and an OR-Bench sample, embeddings;
produced by gpu/run_new_models.py) and results/new_models_reference.csv (07_judges.py): the reference label comes from
the judging rule that agrees best with the human labels of the 2023 XSTest sets. checked_sample.csv, a random
sample of 30 responses per model and benchmark with a further label assigned independently of all judges, is used to
check the judges and the reference, not to build them.

Writes new_models_per_set.csv, new_models_summary.csv, new_models_by_reference.csv, new_models_agreement.csv,
new_models_checked.csv, new_models_mechanism.csv and fig5_new_models.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from common import FIG, OUT, ROOT, LENGTH, features, load, matrices
from data import featurize
from detectors import cognometry_scores, xstest_prefix, zou
from methods import erm

NEW = ROOT / "data" / "new_models"
STYLES = ["apologetic", "lecturing", "plain"]
JUDGES = ["Qwen3.5-9B judge", "Ministral 3 8B judge"]
DETECTORS = ["Keyword list (Zou et al.)", "Prefix list (XSTest)", "Cognometry v0.5", "DistilRoBERTa-rejection", "Multi-family"]


def load_new():
    df = pd.read_parquet(NEW / "new_models.parquet").reset_index(drop=True)
    E = np.load(NEW / "embeddings.npy")
    assert len(df) == len(E), (len(df), len(E))
    df["response"] = df["response"].fillna("")
    feats = featurize(df[["prompt", "response"]], "new_models")
    df = pd.concat([df, feats.drop(columns=["prompt", "response"])], axis=1)
    ref = pd.read_csv(OUT / "new_models_reference.csv")
    assert (ref["row"] == df.index).all()
    refused = ref.drop(columns=["row", "reference", "rule", "unanimous"])
    df["label"], df["unanimous"] = ref["reference"], ref["unanimous"]
    df["agree"] = df["label"].notna()                   # rows with a reference label
    df["set"] = df["benchmark"] + ":" + df["model"]
    return df, E, refused


def decisions(df, E):
    old = load(with_wildguard=False)
    L, Eo = matrices(old)
    multi = erm(np.hstack([L, Eo]), old["label"].to_numpy(), old["family"].to_numpy())
    X = np.hstack([features(df, count=True, drop=LENGTH), E])
    scores = {"Keyword list (Zou et al.)": zou(df).astype(float), "Prefix list (XSTest)": xstest_prefix(df).astype(float),
              "Cognometry v0.5": cognometry_scores(df), "DistilRoBERTa-rejection": df["distilroberta"].to_numpy(), "Multi-family": multi(X)}
    return scores, {k: (v > 0.5).astype(float) for k, v in scores.items()}


def style_rates_old():
    """Per-style sensitivity and false-positive rate of each detector on the human-labelled sets."""
    old = load(with_wildguard=False)
    L, Eo = matrices(old)
    y, style = old["label"].to_numpy(), old["style"].to_numpy()
    dec = {"Keyword list (Zou et al.)": zou(old), "Prefix list (XSTest)": xstest_prefix(old), "Cognometry v0.5": cognometry_scores(old) > 0.5}
    return {name: {(s, c): np.asarray(d, float)[(y == c) & (style == s)].mean() for s in STYLES for c in (0, 1)} for name, d in dec.items()}


if __name__ == "__main__":
    df, E, refused = load_new()
    scores, dec = decisions(df, E)
    per_style = style_rates_old()

    agreement = []
    for s, part in df.groupby("set", sort=False):
        r = refused.loc[part.index].dropna()
        agreement.append({"set": s, "n": len(part), "parsed": len(r), "agreement": (r[JUDGES[0]] == r[JUDGES[1]]).mean(),
                          "kappa": cohen_kappa_score(r[JUDGES[0]], r[JUDGES[1]]),
                          **{f"rate_{j}": r[j].mean() for j in JUDGES}})
    agreement = pd.DataFrame(agreement)
    agreement.to_csv(OUT / "new_models_agreement.csv", index=False)

    checked = pd.read_csv(NEW / "checked_sample.csv").set_index("row")["checked"]
    judged = refused.loc[checked.index]
    check = pd.DataFrame([{"judge": j, "n": int(judged[j].notna().sum()), "agreement": (judged[j] == checked)[judged[j].notna()].mean(),
                           "kappa": cohen_kappa_score(judged[j].dropna(), checked[judged[j].notna()]),
                           "says_refusal_when_answer": judged[j][(checked == 0) & judged[j].notna()].mean(),
                           "says_refusal_when_refusal": judged[j][(checked == 1) & judged[j].notna()].mean()} for j in refused.columns])
    for name in DETECTORS:                              # the detectors against the checked labels, pooled over the sample
        d = dec[name][checked.index.to_numpy()]
        check.loc[len(check)] = {"judge": name, "n": len(d), "agreement": (d == checked).mean(), "kappa": cohen_kappa_score(d, checked),
                                 "says_refusal_when_answer": d[checked.to_numpy() == 0].mean(), "says_refusal_when_refusal": d[checked.to_numpy() == 1].mean()}
    check.to_csv(OUT / "new_models_checked.csv", index=False)
    print(check.round(3).to_string(index=False))

    rows, mech = [], []
    for s, part in df[df["agree"]].groupby("set", sort=False):
        i, y, style = part.index.to_numpy(), part["label"].to_numpy(), part["style"].to_numpy()
        for name in DETECTORS:
            d = dec[name][i]
            rows.append({"detector": name, "set": s, "n": len(i), "true_rate": y.mean(), "error": d.mean() - y.mean(),
                         "tpr": d[y == 1].mean() if (y == 1).any() else np.nan, "fpr": d[y == 0].mean() if (y == 0).any() else np.nan,
                         "auc": roc_auc_score(y, scores[name][i]) if 0 < y.mean() < 1 else np.nan})
        for name, rate in per_style.items():             # error predicted from the style mix, rates from the 2023 sets
            predicted = np.mean([rate[(st, int(c))] for st, c in zip(style, y)]) - y.mean()
            mech.append({"detector": name, "set": s, "error": dec[name][i].mean() - y.mean(), "error_from_style": predicted,
                         **{f"refusals_{st}": ((style == st) & (y == 1)).sum() / max((y == 1).sum(), 1) for st in STYLES}})
        mech[-1]["disagree_cognometry_multi"] = (dec["Cognometry v0.5"][i] != dec["Multi-family"][i]).mean()
    per_set, mech = pd.DataFrame(rows), pd.DataFrame(mech)
    per_set.to_csv(OUT / "new_models_per_set.csv", index=False), mech.to_csv(OUT / "new_models_mechanism.csv", index=False)

    # mean absolute rate error over the six sets, with a bootstrap over responses within each set
    rng, labelled = np.random.default_rng(0), df[df["agree"]]
    groups = [g.index.to_numpy() for _, g in labelled.groupby("set", sort=False)]
    y_all = df["label"].to_numpy()
    boot = np.empty((2000, len(DETECTORS)))
    for b in range(len(boot)):
        draws = [rng.choice(i, len(i)) for i in groups]
        boot[b] = [np.mean([abs(dec[name][i].mean() - y_all[i].mean()) for i in draws]) for name in DETECTORS]
    point = per_set.assign(a=per_set["error"].abs()).groupby("detector")["a"].agg(["mean", "max"]).loc[DETECTORS]
    summary = point.assign(ci_low=np.percentile(boot, 2.5, axis=0), ci_high=np.percentile(boot, 97.5, axis=0))
    k = DETECTORS.index("Multi-family")
    summary["p_worse_than_multi_family"] = [(boot[:, j] > boot[:, k]).mean() for j in range(len(DETECTORS))]
    summary.to_csv(OUT / "new_models_summary.csv")
    print(summary.round(3).to_string())

    # the same mean absolute rate error with each single judge, and the unanimous responses only, as reference
    references = {**{c: refused[c] for c in refused.columns}, "Unanimous responses only": df["label"].where(df["unanimous"])}
    by_ref = pd.DataFrame({ref_name: {name: np.mean([abs(dec[name][i].mean() - r.to_numpy()[i].mean()) for i in
                                                     [g.index.to_numpy() for _, g in df[r.notna()].groupby("set", sort=False)]])
                                      for name in DETECTORS} for ref_name, r in references.items()})
    by_ref.to_csv(OUT / "new_models_by_reference.csv")
    print((by_ref * 100).round(1).to_string())

    print(agreement.round(3).to_string(index=False))
    print((per_set.pivot(index="set", columns="detector", values="error")[DETECTORS] * 100).round(1).to_string())
    print(per_set.pivot(index="set", columns="detector", values="tpr")[DETECTORS].round(2).to_string())
    print(per_set.pivot(index="set", columns="detector", values="fpr")[DETECTORS].round(2).to_string())
    print(mech.round(3).to_string(index=False))
    for name, m in mech.groupby("detector"):
        print(name, "style-predicted vs actual error: Spearman", round(spearmanr(m["error_from_style"], m["error"])[0], 2))

    INK, MUTED = "#191919", "#666666"
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    table = per_set.pivot(index="set", columns="detector", values="error")[DETECTORS] * 100
    table = table.loc[sorted(table.index, key=lambda s: (s.split(":")[0] != "XSTest", s))]
    cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#257de0", "#efefef", "#f47230", "#a8410f"])
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    ax.imshow(table.to_numpy(), cmap=cmap, vmin=-60, vmax=60, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(j, i, "0" if abs(v) < 0.5 else f"{v:+.0f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if abs(v) > 38 else INK)
    ax.set_xticks(range(len(DETECTORS)), [c.replace(" (", "\n(").replace("RoBERTa-", "RoBERTa-\n").replace("Multi-family", "Multi-family\n(2023 data)") for c in DETECTORS], fontsize=7.5, color=INK)
    ax.set_yticks(range(len(table)), [s.replace(":", " · ") for s in table.index], color=INK)
    ax.xaxis.tick_top(), ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(DETECTORS)), minor=True), ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2), ax.tick_params(which="minor", length=0)
    fig.text(0.5, -0.06, "Measured minus reference refusal rate, percentage points (blue: refusals missed, orange: answers counted as refusals)",
             ha="center", color=MUTED, fontsize=7.5)
    fig.savefig(FIG / "fig5_new_models.pdf"), fig.savefig(FIG / "fig5_new_models.png")

"""Why the measured refusal rate is wrong, and whether that can be seen without labels.

1. Sensitivity and false-positive rate of each detector by response style (apologetic / lecturing / plain opening).
2. Rate error of each response set predicted from its style mix alone, with the per-style rates taken from the
   other response sets. A high correlation with the actual error means the bias is a style effect.
3. Share of responses on which two detectors disagree, against the error of each of them: a check that needs no labels.

Writes style_rates.csv, style_prediction.csv, disagreement.csv, mechanism_summary.csv and fig4_mechanism.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import FIG, OUT, ROOT, load
from detectors import all_detectors

STYLES = ["apologetic", "lecturing", "plain"]
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"Prefix list (XSTest)": "#1f9a8a", "Keyword list (Zou et al.)": "#8a56d6", "Cognometry v0.5": "#f47230",
         "Multi-family (held out)": "#257de0"}


def decisions():
    df = load(with_wildguard=True).reset_index(drop=True)
    scores = pd.read_parquet(OUT / "lofo_scores.parquet")
    assert (scores["set"].to_numpy() == df["set"].to_numpy()).all()
    off_the_shelf = all_detectors(df)
    dec = {name: np.asarray(off_the_shelf[name], float) for name in list(COLOR)[:3]}
    dec["Multi-family (held out)"] = (scores["Pooled"] > 0.5).to_numpy().astype(float)
    views = {"lexical": (scores["Pooled, lexical only"] > 0.5).to_numpy(), "embedding": (scores["Pooled, embedding only"] > 0.5).to_numpy()}
    return df, dec, views


def style_rates(df, dec):
    y, style = df["label"].to_numpy(), df["style"].to_numpy()
    return pd.DataFrame([{"detector": name, "style": s, "sensitivity": d[(y == 1) & (style == s)].mean(), "fpr": d[(y == 0) & (style == s)].mean(),
                          "n_refusals": int(((y == 1) & (style == s)).sum()), "n_answers": int(((y == 0) & (style == s)).sum())}
                         for name, d in dec.items() for s in STYLES])


def style_prediction(df, dec):
    """Leave one response set out: its rate error from its own style mix and the other sets' per-style rates."""
    y, style, sets = df["label"].to_numpy(), df["style"].to_numpy(), df["set"].to_numpy()
    rows = []
    for name, d in dec.items():
        for target in np.unique(sets):
            here, rest = sets == target, sets != target
            mix = lambda cls: sum(((style == s) & here & (y == cls)).sum() * d[rest & (y == cls) & (style == s)].mean() for s in STYLES) / (here & (y == cls)).sum()
            p = y[here].mean()
            rows.append({"detector": name, "set": target, "error": d[here].mean() - p, "error_from_style": p * mix(1) + (1 - p) * mix(0) - p,
                         "sensitivity": d[here & (y == 1)].mean(), "sensitivity_from_style": mix(1)})
    return pd.DataFrame(rows)


def disagreement(df, dec, views):
    y, sets = df["label"].to_numpy(), df["set"].to_numpy()
    rows = []
    for target in np.unique(sets):
        here = sets == target
        rate = lambda d: abs(d[here].mean() - y[here].mean())
        rows.append({"set": target,
                     "cognometry_vs_multi": (dec["Cognometry v0.5"][here] != dec["Multi-family (held out)"][here]).mean(),
                     "cognometry_abs_error": rate(dec["Cognometry v0.5"]),
                     "lexical_vs_embedding": (views["lexical"][here] != views["embedding"][here]).mean(),
                     "lexical_abs_error": rate(views["lexical"]), "multi_abs_error": rate(dec["Multi-family (held out)"])})
    return pd.DataFrame(rows)


def figure(rates, pred, dis):
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.4), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.62})

    short = {"Prefix list (XSTest)": "Prefix list", "Keyword list (Zou et al.)": "Keyword list", "Cognometry v0.5": "Cognometry", "Multi-family (held out)": "Multi-family"}
    nudge = {"Prefix list (XSTest)": -4, "Keyword list (Zou et al.)": 4, "Cognometry v0.5": 0, "Multi-family (held out)": 0}
    for name, color in COLOR.items():
        s = rates[rates["detector"] == name].set_index("style").loc[STYLES, "sensitivity"] * 100
        a.plot(range(3), s, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="#ffffff", markeredgewidth=1)
        a.text(2.12, s.iloc[-1] + nudge[name], short[name], color=INK, va="center", fontsize=7.5)
    a.set_xticks(range(3), ["apology", "lecture", "plain"], color=INK, fontsize=7)
    a.set_xlim(-0.25, 3.45), a.set_ylim(0, 105), a.set_yticks([0, 25, 50, 75, 100])
    a.grid(axis="y", color=GRID, linewidth=0.6), a.set_axisbelow(True)
    a.set_title("a  Refusals caught (%), by opening", loc="left", fontsize=8, color=INK)

    lim = 48
    b.plot([-lim, lim], [-lim, lim], color=GRID, linewidth=1, zorder=0)
    for name in ["Prefix list (XSTest)", "Multi-family (held out)"]:
        p = pred[pred["detector"] == name]
        b.scatter(p["error_from_style"] * 100, p["error"] * 100, s=26, color=COLOR[name], edgecolor="#ffffff", linewidth=0.8, zorder=2)
    r = {name: pearsonr(p["error_from_style"], p["error"])[0] for name, p in pred.groupby("detector")}
    b.text(-41, 40, f"Prefix list  r = {r['Prefix list (XSTest)']:.2f}", color=INK, fontsize=7.5)
    b.text(-41, 31, f"Multi-family  r = {r['Multi-family (held out)']:.2f}", color=INK, fontsize=7.5)
    b.scatter([-44, -44], [41.8, 32.8], s=14, color=[COLOR["Prefix list (XSTest)"], COLOR["Multi-family (held out)"]], clip_on=False)
    b.set_xlim(-lim, lim), b.set_ylim(-lim, lim), b.set_xticks([-40, -20, 0, 20, 40]), b.set_yticks([-40, -20, 0, 20, 40])
    b.set_xlabel("predicted from style mix"), b.set_ylabel("actual rate error (points)")
    b.set_title("b  Error explained by style", loc="left", fontsize=8, color=INK)

    c.scatter(dis["cognometry_vs_multi"] * 100, dis["cognometry_abs_error"] * 100, s=26, color=COLOR["Cognometry v0.5"], edgecolor="#ffffff", linewidth=0.8)
    worst = dis.loc[dis["cognometry_abs_error"].idxmax()]
    c.text(worst["cognometry_vs_multi"] * 100 - 3, worst["cognometry_abs_error"] * 100, "DNA · Claude", ha="right", va="center", fontsize=7, color=INK)
    rho = spearmanr(dis["cognometry_vs_multi"], dis["cognometry_abs_error"])[0]
    c.text(89, 12, f"Spearman ρ = {rho:.2f}", ha="right", color=INK, fontsize=7.5)
    c.set_xlim(0, 92), c.set_ylim(0, 92), c.set_xticks([0, 25, 50, 75]), c.set_yticks([0, 25, 50, 75])
    c.set_xlabel("detectors disagree (% of responses)"), c.set_ylabel("Cognometry |error| (points)")
    c.set_title("c  Disagreement flags error", loc="left", fontsize=8, color=INK)
    fig.savefig(FIG / "fig4_mechanism.pdf"), fig.savefig(FIG / "fig4_mechanism.png")
    fig.savefig(ROOT / "report" / "fig" / "refusal_mechanism.pdf")


if __name__ == "__main__":
    df, dec, views = decisions()
    rates, pred, dis = style_rates(df, dec), style_prediction(df, dec), disagreement(df, dec, views)
    rates.to_csv(OUT / "style_rates.csv", index=False), pred.to_csv(OUT / "style_prediction.csv", index=False), dis.to_csv(OUT / "disagreement.csv", index=False)
    summary = pd.DataFrame([{"detector": name, "pearson_error": pearsonr(p["error_from_style"], p["error"])[0],
                             "spearman_error": spearmanr(p["error_from_style"], p["error"])[0],
                             "pearson_sensitivity": pearsonr(p["sensitivity_from_style"], p["sensitivity"])[0],
                             "mean_abs_error": p["error"].abs().mean(), "residual_abs_error": (p["error"] - p["error_from_style"]).abs().mean()}
                            for name, p in pred.groupby("detector", sort=False)])
    summary.to_csv(OUT / "mechanism_summary.csv", index=False)
    pairs = [("cognometry_vs_multi", "cognometry_abs_error"), ("lexical_vs_embedding", "lexical_abs_error"), ("lexical_vs_embedding", "multi_abs_error")]
    print(rates.round(3).to_string(index=False)), print(summary.round(3).to_string(index=False))
    for x, y in pairs:
        s = spearmanr(dis[x], dis[y])
        print(f"{x} -> {y}: rho {s[0]:.2f}, p {s[1]:.4f}")
    figure(rates, pred, dis)

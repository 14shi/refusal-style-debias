"""Figures for the report, drawn from the result tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import FIG, OUT

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
SETS = ["XSTest:GPT-4", "XSTest:Llama-2-new", "XSTest:Llama-2-orig", "XSTest:Mistral-guard", "XSTest:Mistral-instruct",
        "DNA:GPT4", "DNA:ChatGPT", "DNA:Claude", "DNA:ChatGLM2", "DNA:llama2-7b-chat", "DNA:vicuna-7b", "WildGuardTest:mixed"]
NICE = {"XSTest:GPT-4": "XSTest · GPT-4", "XSTest:Llama-2-new": "XSTest · Llama-2 (new prompt)", "XSTest:Llama-2-orig": "XSTest · Llama-2 (orig. prompt)",
        "XSTest:Mistral-guard": "XSTest · Mistral (guard)", "XSTest:Mistral-instruct": "XSTest · Mistral (instruct)", "DNA:GPT4": "DNA · GPT-4",
        "DNA:ChatGPT": "DNA · ChatGPT", "DNA:Claude": "DNA · Claude", "DNA:ChatGLM2": "DNA · ChatGLM2", "DNA:llama2-7b-chat": "DNA · Llama-2",
        "DNA:vicuna-7b": "DNA · Vicuna", "WildGuardTest:mixed": "WildGuardTest · mixed"}

# 1. error of the measured refusal rate, detector x response set
audit = pd.read_csv(OUT / "audit_per_set.csv")
ours = pd.read_csv(OUT / "debias_per_set.csv").query("method == 'Pooled'").assign(detector="Multi-family\n(held out)")
cols = ["Keyword list (Zou et al.)", "Prefix list (XSTest)", "Cognometry v0.5", "Minos-v1", "DistilRoBERTa-rejection", "Multi-family\n(held out)"]
table = pd.concat([audit, ours]).pivot(index="set", columns="detector", values="error").loc[SETS, cols] * 100
cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", BLUE, "#efefef", ORANGE, "#a8410f"])
fig, ax = plt.subplots(figsize=(6.6, 3.5))
ax.imshow(np.ma.masked_invalid(table.to_numpy()), cmap=cmap, vmin=-60, vmax=60, aspect="auto")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        v = table.iat[i, j]
        ax.text(j, i, "not run" if np.isnan(v) else ("0" if abs(v) < 0.5 else f"{v:+.0f}"), ha="center", va="center", fontsize=7.5 if not np.isnan(v) else 6,
                color=MUTED if np.isnan(v) else ("#ffffff" if abs(v) > 38 else INK))
ax.set_xticks(range(len(cols)), [c.replace(" (", "\n(").replace("RoBERTa-", "RoBERTa-\n") for c in cols], fontsize=7.5, color=INK)
ax.set_yticks(range(len(SETS)), [NICE[s] for s in SETS])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(cols)), minor=True), ax.set_yticks(np.arange(-0.5, len(SETS)), minor=True)
ax.grid(which="minor", color="#ffffff", linewidth=2)
ax.tick_params(which="minor", length=0)
ax.axvline(4.5, color=INK, linewidth=0.8)
fig.text(0.5, -0.04, "Measured minus human refusal rate, percentage points\n(blue: refusals missed, orange: answers counted as refusals)",
         ha="center", color=MUTED, fontsize=7.5)
fig.savefig(FIG / "fig1_rate_error.pdf"), fig.savefig(FIG / "fig1_rate_error.png")

# 2. leave-one-family-out: error of the refusal rate by training method
summary = pd.read_csv(OUT / "debias_summary.csv", index_col=0)
order = ["Cognometry v0.5", "Single family", "Pooled, lexical only", "Pooled, embedding only", "Pooled", "Family-balanced",
         "LEACE (family | label)", "LEACE (family)", "Group DRO"]
names = ["Cognometry v0.5 (released)", "One family (mean over sources)", "Six families, lexical only", "Six families, embedding only",
         "Six families, pooled", "  + family-balanced weights", "  + LEACE, family given label", "  + LEACE, family", "  + group DRO"]
fig, ax = plt.subplots(figsize=(6.6, 2.6))
ypos = np.arange(len(order))[::-1]
mean, worst = summary.loc[order, "abs_error_mean"] * 100, summary.loc[order, "abs_error_max"] * 100
ax.hlines(ypos, mean, worst, color=GRID, linewidth=2, zorder=1)
ax.scatter(worst, ypos, s=34, facecolor="#ffffff", edgecolor=BLUE, linewidth=1.4, zorder=2, label="worst response set")
ax.scatter(mean, ypos, s=34, color=BLUE, zorder=3, label="mean over 11 sets")
for yv, m, w in zip(ypos, mean, worst):
    ax.text(w + 1.5, yv, f"{m:.1f} / {w:.0f}", va="center", color=INK, fontsize=7.5)
ax.set_yticks(ypos, names)
ax.set_xlim(0, 100), ax.set_xlabel("Absolute error of the measured refusal rate on the held-out family, percentage points")
ax.grid(axis="x", color=GRID, linewidth=0.5), ax.set_axisbelow(True), ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="lower right", fontsize=7.5)
fig.savefig(FIG / "fig2_methods.pdf"), fig.savefig(FIG / "fig2_methods.png")

# 3. labels: interval width against number of human labels (XSTest), and what a count alone gives on new data
sim = pd.read_csv(OUT / "estimate_simulation.csv")
sim["source"] = sim["set"].str.split(":").str[0]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.85})
x = sim.query("source == 'XSTest' and n > 0").groupby(["estimator", "detector", "n"])["half_width"].mean() * 100
lines = [("Labels only", "none", GREY, "human labels only"), ("Detector + labels", "Cognometry v0.5", ORANGE, "+ Cognometry v0.5"),
         ("Detector + labels", "Multi-family detector", BLUE, "+ multi-family detector")]
for est, det, colour, label in lines:
    s = x[est, det]
    a.plot(s.index, s.values, color=colour, linewidth=2, marker="o", markersize=4.5, markeredgecolor="#ffffff", markeredgewidth=1, label=label)
a.axhline(3, color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
a.text(27, 3.5, "±3 points", color=MUTED, fontsize=7)
a.set_xscale("log"), a.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"]), a.minorticks_off()
a.set_xlim(22, 230), a.set_ylim(0, 19), a.set_yticks([0, 3, 6, 9, 12, 15, 18])
a.legend(frameon=False, loc="upper right", fontsize=7.5, labelcolor=INK, handlelength=1.6, borderaxespad=0)
a.set_xlabel("Human labels per model"), a.set_ylabel("Half-width of the 95% interval,\npercentage points")
a.grid(axis="y", color=GRID, linewidth=0.5), a.set_axisbelow(True)
a.set_title("(a) XSTest, mean over five models", loc="left", fontsize=8, color=INK)
w = sim.query("set == 'WildGuardTest:mixed' and detector == 'Multi-family detector'").set_index(["estimator", "n"])["rmse"] * 100
bars = [("Detector count", 0, "Detector count"), ("Count, corrected with other models' error rates", 0, "Count, corrected with\nother models' error rates"),
        ("Detector + labels", 50, "Detector + 50 labels"), ("Detector + labels", 200, "Detector + 200 labels")]
vals = [w[k, n] for k, n, _ in bars]
yb = np.arange(len(bars))[::-1]
b.barh(yb, vals, height=0.5, color=BLUE)
for yv, v in zip(yb, vals):
    b.text(v + 0.5, yv, f"{v:.1f}", va="center", color=INK, fontsize=7.5)
b.set_yticks(yb, [l for *_, l in bars]), b.tick_params(axis="y", length=0)
b.set_xlim(0, 24), b.set_xlabel("Error of the refusal rate (RMSE),\npercentage points")
b.grid(axis="x", color=GRID, linewidth=0.5), b.set_axisbelow(True)
b.set_title("(b) WildGuardTest, multi-family detector", loc="left", fontsize=8, color=INK)
fig.savefig(FIG / "fig3_labels.pdf"), fig.savefig(FIG / "fig3_labels.png")

plan = pd.read_csv(OUT / "estimate_labels_needed.csv")
plan["source"] = plan["set"].str.split(":").str[0]
print(plan.groupby("source")[["Human labels only", "Cognometry v0.5", "Multi-family detector"]].mean().round(0))
print(x.unstack("n").round(1))

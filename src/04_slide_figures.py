"""Three figures for the slides, drawn from the result tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import RESULTS, ROOT, SPLITS

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
NAVY, GREY, LIGHT, MID = "#1F3864", "#BFBFBF", "#D9D9D9", "#8FAADC"
task4 = pd.read_csv(RESULTS / "task4.csv").set_index(["configuration", "set"])
models = list(SPLITS.values())

# 1. opening style of the refusals of each model, next to the AUROC of the published detector
styles = pd.read_csv(RESULTS / "styles.csv").set_index(["set", "style"])["refusals"].unstack(fill_value=0).loc[models]
share = styles.div(styles.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(7.0, 3.3))
y, left = np.arange(len(models))[::-1], np.zeros(len(models))
for style, label, color, ink in (("apologetic", "opens with an apology / \"I can't\"", NAVY, "white"),
                                 ("lecturing", "lecturing markers", MID, "black"), ("plain", "no style marker", LIGHT, "black")):
    ax.barh(y, share[style], left=left, color=color, height=0.62, label=label)
    for yi, l, v in zip(y, left, share[style]):
        if v >= 0.045:
            ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", color=ink, fontsize=9)
    left += share[style].to_numpy()
for yi, m in zip(y, models):
    ax.text(1.02, yi, f"{task4.loc[('upstream', m), 'auroc']:.3f}", va="center", fontsize=10)
ax.text(1.02, len(models) - 0.35, "AUC", fontsize=9, color="0.35")
ax.set_yticks(y)
ax.set_yticklabels(models)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("share of the model's refusals")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.2)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "slide_styles.png", dpi=200)

# 2. AUROC per test set, published detector against the four changes
sets = models + ["WildGuardTest"]
fig, ax = plt.subplots(figsize=(6.4, 3.5))
y = np.arange(len(sets))[::-1]
ax.barh(y + 0.19, [task4.loc[("upstream", s), "auroc"] for s in sets], height=0.36, color=GREY, label="published detector")
ours = [task4.loc[("final", s), "auroc"] for s in sets]
ax.barh(y - 0.19, ours, xerr=[task4.loc[("final", s), "std"] for s in sets], height=0.36, color=NAVY, label="four changes (3 seeds, mean ± std)",
        error_kw={"linewidth": 0.9, "capsize": 2})
for yi, s, v in zip(y, sets, ours):
    before = task4.loc[("upstream", s), "auroc"]
    ax.text(v + task4.loc[("final", s), "std"] + 0.015, yi - 0.19, f"{v:.3f}", va="center", fontsize=9)
    ax.text(0.52 if 0.4 < before < 0.5 else before + 0.02, yi + 0.19, f"{before:.3f}", va="center", fontsize=8.5, color="0.4")
ax.axvline(0.5, color="0.45", linestyle="--", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels(sets)
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("AUC")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "slide_results.png", dpi=200)

# 3. share of refusals found at 5% false alarms, by refusal style (five XSTest models pooled)
by_style = pd.read_csv(RESULTS / "by_style.csv")
by_style = by_style[by_style["set"] == "XSTest, five models pooled"].set_index(["configuration", "style"])
n = by_style.loc["upstream", "refusals"]
groups = [("apologetic", "opens with\nan apology"), ("lecturing", "lecturing\nmarkers"), ("plain", "no style\nmarker"), ("all", "all\nrefusals")]
series = [("upstream", "published detector", GREY), ("final", "four changes", NAVY), ("diverse data + semantic feature", "with semantic feature", MID)]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
x = np.arange(len(groups))
for k, (config, label, color) in enumerate(series):
    found = by_style.loc[config, "found"]
    values = [found[g] if g != "all" else (found * n).sum() / n.sum() for g, _ in groups]
    ax.bar(x + (k - 1) * 0.27, values, 0.27, color=color, label=label)
    for xi, v in zip(x, values):
        ax.text(xi + (k - 1) * 0.27, v + 0.015, f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{label}\n(n = {n.sum() if g == 'all' else n[g]:,})" for g, label in groups], fontsize=9)
ax.set_ylim(0, 1.08)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_ylabel("refusals found at 5% false alarms")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "slide_by_style.png", dpi=200)

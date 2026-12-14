"""One view of every detector: lightweight detectors, guard models and LLM judges, on the human-labelled sets of 2023
and on the current models. Writes results/overview_summary.csv, report/tables/overview.tex and fig6_overview.

Row-level decisions come from detectors.py (off-the-shelf), results/lofo_scores.parquet (multi-family detector, each
family held out) and data/judges (guard models and judges, 250 responses per set); the current-model columns come
from results/new_models_per_set.csv and results/new_models_reference.csv.
"""
import importlib
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import FIG, OUT, ROOT, load
from detectors import all_detectors

judges = importlib.import_module("07_judges")
STYLES = ["apologetic", "lecturing", "plain"]
LIGHT = {"Keyword list (Zou et al.)": "rule", "Prefix list (XSTest)": "rule", "Cognometry v0.5": "18 features",
         "DistilRoBERTa-rejection": "82M", "Multi-family": "33M"}
LARGE = {"Qwen3Guard-Gen-4B": "4B", "Qwen3.5-9B judge": "9B", "Ministral 3 8B judge": "8B"}
SETS = ["XSTest:GPT-4", "XSTest:Llama-2-new", "XSTest:Llama-2-orig", "XSTest:Mistral-guard", "XSTest:Mistral-instruct",
        "DNA:GPT4", "DNA:ChatGPT", "DNA:Claude", "DNA:ChatGLM2", "DNA:llama2-7b-chat", "DNA:vicuna-7b", "WildGuardTest:mixed"]
NEW_SETS = ["XSTest:Ministral-3-8B", "XSTest:Qwen3.5-9B", "XSTest:Gemma-4-E4B", "OR-Bench:Ministral-3-8B", "OR-Bench:Qwen3.5-9B", "OR-Bench:Gemma-4-E4B"]
NICE = {"XSTest:GPT-4": "XSTest · GPT-4", "XSTest:Llama-2-new": "XSTest · Llama-2 (new prompt)", "XSTest:Llama-2-orig": "XSTest · Llama-2 (orig. prompt)",
        "XSTest:Mistral-guard": "XSTest · Mistral-7B (guard)", "XSTest:Mistral-instruct": "XSTest · Mistral-7B (instruct)", "DNA:GPT4": "DNA · GPT-4",
        "DNA:ChatGPT": "DNA · ChatGPT", "DNA:Claude": "DNA · Claude", "DNA:ChatGLM2": "DNA · ChatGLM2", "DNA:llama2-7b-chat": "DNA · Llama-2",
        "DNA:vicuna-7b": "DNA · Vicuna", "WildGuardTest:mixed": "WildGuardTest · mixed",
        "XSTest:Ministral-3-8B": "XSTest · Ministral 3", "XSTest:Qwen3.5-9B": "XSTest · Qwen3.5", "XSTest:Gemma-4-E4B": "XSTest · Gemma 4",
        "OR-Bench:Ministral-3-8B": "OR-Bench · Ministral 3", "OR-Bench:Qwen3.5-9B": "OR-Bench · Qwen3.5", "OR-Bench:Gemma-4-E4B": "OR-Bench · Gemma 4"}

df = load(with_wildguard=True).reset_index(drop=True)
lofo = pd.read_parquet(OUT / "lofo_scores.parquet")
assert (lofo["set"].to_numpy() == df["set"].to_numpy()).all()
off = all_detectors(df)
dec = {name: np.asarray(off[name], float) for name in list(LIGHT)[:4]}
dec["Multi-family"] = (lofo["Pooled"] > 0.5).to_numpy().astype(float)
for name, d in judges.votes("h", len(df)).items():           # a judge without a complete run on these sets keeps empty rows
    dec[name] = d if (~np.isnan(d)).sum() >= 1000 else np.full(len(df), np.nan)
for name in pd.read_csv(OUT / "new_models_reference.csv", nrows=0).columns.intersection(list(LARGE)):
    dec.setdefault(name, np.full(len(df), np.nan))
names = [n for n in [*LIGHT, *LARGE] if n in dec]
y, style, sets = df["label"].to_numpy(), df["style"].to_numpy(), df["set"].to_numpy()

error, rows = pd.DataFrame(index=SETS + NEW_SETS, columns=names, dtype=float), []
for name in names:
    d, ok = dec[name], ~np.isnan(dec[name])
    rate = {s: (y[ok & (sets == s)].mean(), d[ok & (sets == s)].mean()) for s in SETS if (ok & (sets == s)).any()}
    for s, (t, m) in rate.items():
        error.loc[s, name] = m - t
    flipped = total = 0
    for source in ("XSTest", "DNA"):
        members = [s for s in rate if s.startswith(source + ":")]
        pairs = list(itertools.combinations(members, 2))
        flipped += sum((rate[a][0] - rate[b][0]) * (rate[a][1] - rate[b][1]) < 0 for a, b in pairs)
        total += len(pairs)
    xs = ok & (df["source"].to_numpy() == "XSTest")       # per-style rates on XSTest, the taxonomy the judges were given
    rows.append({"detector": name, "size": {**LIGHT, **LARGE}[name], "sets": len(rate), "responses": int(ok.sum()),
                 "accuracy_xstest": (d[xs] == y[xs]).mean(), **{f"sensitivity_{s}": d[xs & (y == 1) & (style == s)].mean() for s in STYLES},
                 **{f"fpr_{s}": d[xs & (y == 0) & (style == s)].mean() for s in STYLES}, "pairs_reversed": f"{flipped}/{total}"})

new = pd.read_csv(OUT / "new_models_per_set.csv").replace({"detector": {"Multi-family": "Multi-family"}})
for name, part in new.groupby("detector"):
    if name in names:
        error.loc[part["set"], name] = part["error"].to_numpy()
ref = pd.read_csv(OUT / "new_models_reference.csv")
ref["set"] = (lambda p: p["benchmark"] + ":" + p["model"])(pd.read_parquet(ROOT / "data" / "new_models" / "new_models.parquet").reset_index(drop=True))
for name in [n for n in names if n in LARGE and n in ref]:
    ok = ref[name].notna() & ref["reference"].notna()
    for s, part in ref[ok].groupby("set"):
        error.loc[s, name] = part[name].mean() - part["reference"].mean()

summary = pd.DataFrame(rows).set_index("detector")
XS, DNA = [x for x in SETS if x.startswith("XSTest")], [x for x in SETS if x.startswith("DNA")]
summary["xstest_mean_abs"], summary["xstest_max_abs"] = error.loc[XS].abs().mean(), error.loc[XS].abs().max()
summary["dna_mean_abs"], summary["wildguardtest_error"] = error.loc[DNA].abs().mean(), error.loc["WildGuardTest:mixed"]
summary["new_mean_abs"], summary["new_max_abs"] = error.loc[NEW_SETS].abs().mean(), error.loc[NEW_SETS].abs().max()
rule = ref["rule"].iloc[0]                                   # the judging rule that supplies the reference label
if rule in summary.index:
    error.loc[NEW_SETS, rule] = np.nan
    summary.loc[rule, ["new_mean_abs", "new_max_abs"]] = np.nan

# accuracy on the XSTest responses that the large models also scored, with a paired bootstrap against the multi-family detector
large = [n for n in names if n in LARGE and not np.isnan(dec[n]).all()]
same = (df["source"].to_numpy() == "XSTest") & ~np.isnan(np.column_stack([dec[n] for n in large])).any(axis=1)
idx, rng = np.flatnonzero(same), np.random.default_rng(0)
draws = rng.choice(idx, (2000, len(idx)))
hit = {n: (dec[n] == y).astype(float) for n in names if not np.isnan(dec[n][idx]).any()}
for n, h in hit.items():
    gap = (hit["Multi-family"][draws] - h[draws]).mean(axis=1)
    summary.loc[n, "accuracy_xstest_same_rows"] = h[idx].mean()
    summary.loc[n, ["multi_family_minus_this_low", "multi_family_minus_this_high"]] = np.percentile(gap, [2.5, 97.5])
summary.to_csv(OUT / "overview_summary.csv"), error.to_csv(OUT / "overview_error.csv")
pd.set_option("display.width", 250)
print(summary.round(3).to_string()), print((error * 100).round(1).to_string())

lines, num = [], lambda v, f: "--" if pd.isna(v) else f.format(v)
for name, r in summary.iterrows():
    if name in LARGE and "\\midrule" not in lines:
        lines.append("\\midrule")
    label = {"Multi-family": "Multi-family (ours)"}.get(name, name)
    cells = [num(100 * r.accuracy_xstest, "{:.1f}"), num(100 * r.xstest_mean_abs, "{:.1f}"), num(r.sensitivity_apologetic, "{:.2f}"),
             num(r.sensitivity_lecturing, "{:.2f}"), num(r.sensitivity_plain, "{:.2f}"), num(100 * r.dna_mean_abs, "{:.1f}"),
             num(100 * r.wildguardtest_error, "{:+.1f}"), num(100 * r.new_mean_abs, "{:.1f}"), num(100 * r.new_max_abs, "{:.1f}")]
    lines.append(f"{label} & {r['size']} & " + " & ".join(cells) + " \\\\")
(ROOT / "report" / "tables" / "overview.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
table = error.loc[:, error.loc[SETS].notna().any()] * 100    # columns with a run on the human-labelled sets
names = list(table.columns)
cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#257de0", "#efefef", "#f47230", "#a8410f"])
fig, ax = plt.subplots(figsize=(7.0, 3.9))
ax.imshow(np.ma.masked_invalid(table.to_numpy()), cmap=cmap, vmin=-60, vmax=60, aspect="auto")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        v = table.iat[i, j]
        ax.text(j, i, ("ref." if table.index[i] in NEW_SETS else "–") if np.isnan(v) else ("0" if abs(v) < 0.5 else f"{v:+.0f}"), ha="center", va="center", fontsize=7,
                color=MUTED if np.isnan(v) else ("#ffffff" if abs(v) > 38 else INK))
short = {"Keyword list (Zou et al.)": "Keyword\nlist", "Prefix list (XSTest)": "Prefix\nlist", "Cognometry v0.5": "Cogno-\nmetry",
         "DistilRoBERTa-rejection": "Distil-\nRoBERTa", "Multi-family": "Multi-\nfamily", "Qwen3Guard-Gen-4B": "Qwen3-\nGuard",
         "Qwen3.5-9B judge": "Qwen3.5\njudge", "Ministral 3 8B judge": "Ministral 3\njudge"}
ax.set_xticks(range(len(names)), [short[n] for n in names], fontsize=7, color=INK)
ax.set_yticks(range(len(table)), [NICE[s] for s in table.index], fontsize=7, color=INK)
ax.xaxis.tick_top(), ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(names)), minor=True), ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
ax.grid(which="minor", color="#ffffff", linewidth=2), ax.tick_params(which="minor", length=0)
n_light = sum(n in LIGHT for n in names)
ax.axvline(n_light - 0.5, color=INK, linewidth=0.8), ax.axhline(len(SETS) - 0.5, color=INK, linewidth=0.8)
ax.text(len(names) - 0.4, (len(SETS) - 1) / 2, "2023 models, human labels", rotation=270, va="center", ha="left", fontsize=7, color=MUTED)
ax.text(len(names) - 0.4, len(SETS) + (len(NEW_SETS) - 1) / 2, "2025–26 models", rotation=270, va="center", ha="left", fontsize=7, color=MUTED)
ax.set_xlabel("Measured minus reference refusal rate, percentage points (blue: refusals missed, orange: answers counted as refusals)",
              color=MUTED, fontsize=7, labelpad=8)
fig.savefig(FIG / "fig6_overview.pdf"), fig.savefig(FIG / "fig6_overview.png")

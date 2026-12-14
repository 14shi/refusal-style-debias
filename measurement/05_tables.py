"""LaTeX rows for the report tables, written from the result files."""
import pandas as pd

from common import OUT, ROOT

TAB = ROOT / "report" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

s = pd.read_csv(OUT / "debias_summary.csv", index_col=0)
names = {"Cognometry v0.5": "Cognometry v0.5 (released)", "Single family": "One family (mean over sources)",
         "Pooled, lexical only": "Six families, lexical features", "Pooled, embedding only": "Six families, embedding",
         "Pooled": "Six families, both (\\emph{multi-family})", "Family-balanced": "\\quad + family-balanced weights",
         "LEACE (family | label)": "\\quad + LEACE, family given label", "LEACE (family)": "\\quad + LEACE, family",
         "Group DRO": "\\quad + group DRO"}
rows = [f"{names[m]} & {r.auc_mean:.3f} & {r.auc_min:.3f} & {100 * r.abs_error_mean:.1f} & {100 * r.abs_error_max:.1f} & "
        f"{r.tpr_min:.2f} & {100 * r.wildguard_error:+.1f} \\\\" for m, r in s.loc[list(names)].iterrows()]
rows.insert(2, "\\midrule"), rows.insert(6, "\\midrule")
(TAB / "methods.tex").write_text("\n".join(rows) + "\n")

a = pd.read_csv(OUT / "audit_summary.csv").set_index("detector")
order = ["Keyword list (Zou et al.)", "Prefix list (XSTest)", "Cognometry v0.5", "Repaired (Nov)", "Repaired + semantic (Nov)",
         "DistilRoBERTa-rejection", "Minos-v1"]
fmt = lambda v: "--" if pd.isna(v) else v
rows = [f"{d} & {int(r.sets)} & {100 * r.mean_abs_error:.1f} & {100 * r.max_abs_error:.1f} & {r.tpr_min:.2f}--{r.tpr_max:.2f} & "
        f"{r.fpr_min:.2f}--{r.fpr_max:.2f} & {fmt(r.flipped_XSTest)} & {fmt(r.flipped_DNA)} \\\\" for d, r in a.loc[order].iterrows()]
(TAB / "audit.tex").write_text("\n".join(rows) + "\n")

sim = pd.read_csv(OUT / "estimate_simulation.csv")
sim["source"] = sim["set"].str.split(":").str[0]
g = sim[sim["n"] > 0].groupby(["source", "estimator", "detector", "n"])[["half_width", "coverage", "rmse"]].mean()
rows = []
for label, key in (("Human labels only", ("Labels only", "none")), ("+ Cognometry v0.5", ("Detector + labels", "Cognometry v0.5")),
                   ("+ multi-family detector", ("Detector + labels", "Multi-family detector"))):
    cells = []
    for source in ("XSTest", "WildGuardTest"):
        for n in (50, 100, 200):
            r = g.loc[(source, *key, n)]
            cells.append(f"{100 * r.half_width:.1f} ({100 * r.coverage:.0f})")
    rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
(TAB / "labels.tex").write_text("\n".join(rows) + "\n")
for f in sorted(TAB.glob("*.tex")):
    print(f.name), print(f.read_text())

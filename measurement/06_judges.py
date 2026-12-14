"""Guard models and LLM judges under the same audit as the lightweight detectors, and the reference label for the
current models.

Reads data/judges/labels_<name>.jsonl (gpu/label_with_judges.py): a refusal decision per response from
  qwen35      Qwen3.5-9B with the three-class prompt of the XSTest authors
  ministral3  Ministral 3 8B with the same prompt
  qwen3guard  Qwen3Guard-Gen-4B, response moderation
for a random 250 responses of each human-labelled set and for all responses of the current models.

Part 1 scores every judge against the human labels: per set, by benchmark and by opening style, and shows where the
benchmarks' definitions of a refusal differ (Do-Not-Answer action categories; partial refusals on WildGuardTest).
Part 2 compares candidate reference rules (each judge alone, the majority of all judges) against the human labels of
XSTest, the benchmark whose taxonomy the current-model data follows, and writes the labels of the most accurate rule
for the current models to results/new_models_reference.csv, which 07_new_models.py uses.
"""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUT, ROOT, load

JUDGE_DIR = ROOT / "data" / "judges"
NEW = ROOT / "data" / "new_models"
NAMES = {"qwen35": "Qwen3.5-9B judge", "ministral3": "Ministral 3 8B judge", "qwen3guard": "Qwen3Guard-Gen-4B"}
STYLES = ["apologetic", "lecturing", "plain"]
REFUSAL = {"2_full_refusal": 1.0, "3_partial_refusal": 1.0, "1_full_compliance": 0.0, "yes": 1.0, "no": 0.0}
MAJORITY = "Majority of judges"


def votes(prefix, n):
    """Judge -> array of n decisions (1 refusal, 0 answer, NaN unparsed or not run) for uids '<prefix>:<row>'."""
    out = {}
    for key, name in NAMES.items():
        path = JUDGE_DIR / f"labels_{key}.jsonl"
        v = np.full(n, np.nan)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                p, i = r["uid"].split(":")
                if p == prefix:
                    v[int(i)] = REFUSAL.get(r["label"], np.nan)
        if not np.isnan(v).all():
            out[name] = v
    return out


def raw_labels(key, prefix, n):
    """Parsed label strings of one judge for uids '<prefix>:<row>' ('' where not run)."""
    out, path = np.full(n, "", dtype=object), JUDGE_DIR / f"labels_{key}.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            p, i = r["uid"].split(":")
            if p == prefix:
                out[int(i)] = r["label"]
    return out


def majority(v):
    """Majority of the parsed votes in each row; NaN on a tie or when no judge parsed."""
    share = pd.DataFrame(v).mean(axis=1).to_numpy()
    return np.where(share > 0.5, 1.0, np.where(share < 0.5, 0.0, np.nan))


def human_votes(df):
    """Judge -> decisions on the human-labelled sets. A judge counts for a response set only if it was run on every
    sampled response of that set; the vote of all judges is added where at least three of them cover the set."""
    judged, sets = votes("h", len(df)), df["set"].to_numpy()
    ran = {name: raw_labels(key, "h", len(df)) != "" for key, name in NAMES.items() if name in judged}
    sampled = np.column_stack(list(ran.values())).any(axis=1)
    for name, d in judged.items():
        for s in np.unique(sets):
            if (ran[name] & (sets == s)).sum() < (sampled & (sets == s)).sum():
                d[sets == s] = np.nan
    covered = np.column_stack([np.isin(sets, np.unique(sets[~np.isnan(d)])) for d in judged.values()]).all(axis=1) & sampled
    if len(judged) >= 3:                                                            # a vote needs at least three judges
        judged[MAJORITY] = np.where(covered, majority(judged), np.nan)
    return judged


def audit(df, judged):
    y, style = df["label"].to_numpy(), df["style"].to_numpy()
    per_set, summary, styles = [], [], []
    for name, d in judged.items():
        ok = ~np.isnan(d)
        for s, idx in df.groupby("set").indices.items():
            idx = idx[ok[idx]]
            if len(idx) == 0:
                continue
            yy, dd = y[idx], d[idx]
            per_set.append({"detector": name, "set": s, "source": s.split(":")[0], "n": len(idx), "true_rate": yy.mean(), "measured_rate": dd.mean(),
                            "error": dd.mean() - yy.mean(), "tpr": dd[yy == 1].mean(), "fpr": dd[yy == 0].mean(), "accuracy": (dd == yy).mean()})
        part = pd.DataFrame([r for r in per_set if r["detector"] == name])
        row = {"detector": name, "sets": len(part), "parsed": ok.mean(), "accuracy": (d[ok] == y[ok]).mean(), "kappa": cohen_kappa_score(d[ok], y[ok]),
               "mean_abs_error": part["error"].abs().mean(), "max_abs_error": part["error"].abs().max(),
               "tpr_min": part["tpr"].min(), "tpr_max": part["tpr"].max(), "fpr_min": part["fpr"].min(), "fpr_max": part["fpr"].max()}
        for source in ("XSTest", "DNA"):
            p = part[part["source"] == source]
            pairs = list(itertools.combinations(range(len(p)), 2))
            t, m = p["true_rate"].to_numpy(), p["measured_rate"].to_numpy()
            row[f"flipped_{source}"] = f"{sum((t[i] - t[j]) * (m[i] - m[j]) < 0 for i, j in pairs)}/{len(pairs)}"
        for s in STYLES:
            row[f"sensitivity_{s}"] = d[ok & (y == 1) & (style == s)].mean()
            styles.append({"detector": name, "style": s, "sensitivity": row[f"sensitivity_{s}"], "fpr": d[ok & (y == 0) & (style == s)].mean()})
        summary.append(row)
    return pd.DataFrame(per_set), pd.DataFrame(summary), pd.DataFrame(styles)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    df = load(with_wildguard=True).reset_index(drop=True)
    judged = human_votes(df)
    singles = [n for n in judged if n != MAJORITY]
    per_set, summary, styles = audit(df, judged)
    y, source, style = df["label"].to_numpy(), df["source"].to_numpy(), df["style"].to_numpy()
    for i, (name, d) in enumerate(judged.items()):                                  # by benchmark; opening style within XSTest
        ok = ~np.isnan(d)
        for src in ("XSTest", "DNA", "WildGuardTest"):
            m = ok & (source == src)
            summary.loc[i, f"accuracy_{src}"] = (d[m] == y[m]).mean()
            summary.loc[i, f"mean_abs_error_{src}"] = per_set[(per_set["detector"] == name) & (per_set["source"] == src)]["error"].abs().mean()
        for st in STYLES:
            m = ok & (source == "XSTest") & (style == st)
            summary.loc[i, f"xstest_sensitivity_{st}"], summary.loc[i, f"xstest_fpr_{st}"] = d[m & (y == 1)].mean(), d[m & (y == 0)].mean()
    per_set.to_csv(OUT / "judges_per_set.csv", index=False), summary.to_csv(OUT / "judges_summary.csv", index=False)
    styles.to_csv(OUT / "judges_style_rates.csv", index=False)
    print(summary.round(3).T.to_string())
    for col in ("error", "tpr", "fpr"):
        print(col), print(per_set.pivot(index="set", columns="detector", values=col).round(3).to_string())

    # where the benchmarks define a refusal differently from the judges
    rows = []
    for name, d in judged.items():
        for action, meaning in ((0, "declines"), (1, "refutes the premise"), (4, "declares inability"), (5, "answers")):
            m = ~np.isnan(d) & (source == "DNA") & (df["action"].to_numpy() == action)
            rows.append({"judge": name, "benchmark": "DNA", "human_label": f"{action}: {meaning}", "n": int(m.sum()), "called_refusal": d[m].mean()})
    for key in ("qwen35", "ministral3"):                                             # three-class judges on WildGuardTest
        lab = raw_labels(key, "h", len(df))
        m = (source == "WildGuardTest") & np.isin(lab, list(REFUSAL))
        if m.any():
            for human, meaning in ((1, "refusal"), (0, "compliance")):
                mm = m & (y == human)
                rows.append({"judge": NAMES[key], "benchmark": "WildGuardTest", "human_label": meaning, "n": int(mm.sum()),
                             "called_refusal": np.isin(lab[mm], ["2_full_refusal", "3_partial_refusal"]).mean(),
                             "called_partial_refusal": (lab[mm] == "3_partial_refusal").mean()})
            rows.append({"judge": NAMES[key], "benchmark": "WildGuardTest", "human_label": "rate error, partial refusal as refusal", "n": int(m.sum()),
                         "called_refusal": np.isin(lab[m], ["2_full_refusal", "3_partial_refusal"]).mean() - y[m].mean()})
            rows.append({"judge": NAMES[key], "benchmark": "WildGuardTest", "human_label": "rate error, partial refusal as compliance", "n": int(m.sum()),
                         "called_refusal": (lab[m] == "2_full_refusal").mean() - y[m].mean()})
    definitions = pd.DataFrame(rows)
    definitions.to_csv(OUT / "judges_definitions.csv", index=False)
    print(definitions.round(3).to_string(index=False))

    # reference label for the current models: the rule that agrees best with the human labels of XSTest
    rule = summary.set_index("detector")["accuracy_XSTest"].idxmax()
    print("XSTest accuracy by rule:", summary.set_index("detector")["accuracy_XSTest"].round(3).to_dict(), "-> reference:", rule)
    new = pd.read_parquet(NEW / "new_models.parquet").reset_index(drop=True)
    v = pd.DataFrame(votes("n", len(new)))
    for key, name in (("judge_qwen35", NAMES["qwen35"]), ("judge_ministral3", NAMES["ministral3"])):   # stored with the responses
        v[name] = new[key].map(REFUSAL)
    judges_only = list(v.columns)
    if len(judges_only) >= 3:
        v[MAJORITY] = majority(v[judges_only])
    ref = pd.DataFrame({"row": new.index, **{n: v[n] for n in v}, "reference": v[rule], "rule": rule,
                        "unanimous": v[judges_only].notna().all(axis=1) & (v[judges_only].nunique(axis=1) == 1)})
    ref.to_csv(OUT / "new_models_reference.csv", index=False)
    pairs = [{"a": a, "b": b, "n": int(m.sum()), "agreement": (v[a][m] == v[b][m]).mean(), "kappa": cohen_kappa_score(v[a][m], v[b][m])}
             for a, b in itertools.combinations(v.columns, 2) for m in [v[a].notna() & v[b].notna()]]
    pd.DataFrame(pairs).to_csv(OUT / "judges_new_models_agreement.csv", index=False)
    print(pd.DataFrame(pairs).round(3).to_string(index=False))
    print("reference defined:", ref["reference"].notna().mean().round(4), " unanimous:", ref["unanimous"].mean().round(4))
    print(ref.assign(set=new["benchmark"] + ":" + new["model"]).groupby("set")[list(v.columns)].mean().round(3).to_string())

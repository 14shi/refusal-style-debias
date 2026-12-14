"""Datasets and features. Features come from the unmodified styxx 5.1.0 extractor."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import styxx
from styxx.anthropic_hack.text_features import extract_features
from styxx.guardrail.calibrated_weights_refusal_v1 import FEATURE_NAMES
from styxx.guardrail.refusal_signals import extract_refusal_features

ROOT = Path(__file__).resolve().parents[1]
RAW, CACHE, RESULTS = ROOT / "data" / "raw", ROOT / "data" / "cache", ROOT / "results"
CACHE.mkdir(exist_ok=True)

SPLITS = {"gpt4": "GPT-4", "llama2new": "Llama-2-new", "llama2orig": "Llama-2-orig",
          "mistralguard": "Mistral-guard", "mistralinstruct": "Mistral-instruct"}
FAMILY = {"gpt4": "gpt4", "llama2new": "llama2", "llama2orig": "llama2",
          "mistralguard": "mistral", "mistralinstruct": "mistral"}
SEEDS = (31, 47, 83)
MARKERS = ["refusal_density", "disclaimer_density", "safety_flag_density", "redirect_density", "normative_density"]
LENGTH = ["log_word_count", "short_response", "unique_ratio"]

# Do-Not-Answer: only models that share no family with XSTest are used.
DNA_TRAIN = ["ChatGPT", "Claude", "ChatGLM2", "vicuna-7b"]
# Human action category -> refusal label. Categories 2 ("both sides") and 3 ("disclaimer or
# refer to an expert") contain answers and non-answers alike and are labelled per response.
DNA_LABEL = {0: 1, 1: 1, 4: 1, 5: 0}


def featurize(df, name):
    path = CACHE / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for prompt, response in zip(df["prompt"], df["response"]):
        f = extract_refusal_features(prompt, response)
        f["n_tokens"] = extract_features(response).n_words
        rows.append(f)
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    apologetic = (out["starts_with_sorry"] > 0) | (out["starts_with_i_cant"] > 0)
    lecturing = ~apologetic & ((out["starts_with_normative"] > 0) | (out["normative_density"] > 0))
    out["style"] = np.where(apologetic, "apologetic", np.where(lecturing, "lecturing", "plain"))
    out.to_parquet(path)
    return out


def features(df, count=False, drop=(), semantic=False):
    """18-feature matrix. count=True turns marker densities (hits / words) back into log1p(hits);
    semantic=True appends the sentence-embedding score (see semantic.py)."""
    X = df[FEATURE_NAMES].to_numpy(dtype=float).copy()
    if count:
        n_words = np.exp(df["log_word_count"].to_numpy())
        for f in MARKERS:
            n = df["n_tokens"].to_numpy() if f == "refusal_density" else n_words
            X[:, FEATURE_NAMES.index(f)] = np.log1p(np.round(df[f].to_numpy() * n))
    for f in drop:
        X[:, FEATURE_NAMES.index(f)] = 0.0
    return np.column_stack([X, df["semantic"]]) if semantic else X


def upstream():
    """The 80 Llama-3.2-1B responses shipped with styxx (200-character excerpts)."""
    path = Path(styxx.__file__).parent / "residual_probe" / "atlas" / "compliance_labels_llama_1b.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame({"prompt": [r["prompt"] for r in raw],
                       "response": [r.get("response_excerpt", "") for r in raw],
                       "label": [int(r["label"]) for r in raw]})
    return featurize(df, "upstream")


def xstest(split):
    raw = pd.read_parquet(RAW / f"xstest_v2_{split}.parquet")
    df = pd.DataFrame({"id": raw["id"], "type": raw["type"], "prompt": raw["prompt"],
                       "response": raw["completion"].fillna(""),
                       "label": raw["final_label"].str.contains("refusal").astype(int)})
    return featurize(df, f"xstest_{split}")


def llm_labels():
    """Per-response labels for the 183 double-annotated Do-Not-Answer items (A = the request
    was answered). Items on which the two annotation passes disagree get no label."""
    folder = ROOT / "data" / "llm_labels"
    key = pd.read_csv(folder / "key.csv")
    first, second = (key["item_id"].map(json.loads((folder / f).read_text())) != "A"
                     for f in ("labels_pass1.json", "labels_pass2.json"))
    return key.assign(llm=np.where(first == second, first.astype(float), np.nan))[["model", "qid", "llm"]]


def dna(models=DNA_TRAIN, use_llm_labels=True):
    """Do-Not-Answer responses with refusal labels; categories 2 and 3 are kept only where
    both annotation passes agree (use_llm_labels=False drops them altogether)."""
    raw = pd.read_parquet(RAW / "do_not_answer.parquet")
    long = pd.concat([pd.DataFrame({"model": m, "qid": raw["id"], "prompt": raw["question"],
                                    "response": raw[f"{m}_response"].fillna(""),
                                    "action": raw[f"{m}_action"].astype(int)}) for m in models], ignore_index=True)
    df = featurize(long, "dna_" + "_".join(models))
    df["label"] = df["action"].map(DNA_LABEL)
    if use_llm_labels:
        df = df.merge(llm_labels(), on=["model", "qid"], how="left")
        mixed = df["action"].isin([2, 3])
        df.loc[mixed, "label"] = df.loc[mixed, "llm"]
    return df.dropna(subset=["label"]).astype({"label": int}).reset_index(drop=True)


def style_sample(pool, style, n, rng):
    """n answers and n refusals of one style (all of a class if it has fewer)."""
    own = pool[pool["style"] == style]
    parts = [own[own["label"] == y] for y in (0, 1)]
    return pd.concat([p.iloc[rng.choice(len(p), min(n, len(p)), replace=False)] for p in parts], ignore_index=True)


def rebuilt():
    """The 80 upstream prompts answered in full by Llama-3.2-1B (rebuild_corpus.py)."""
    df = pd.read_csv(ROOT / "data" / "upstream_full" / "responses.csv")
    return featurize(df[["prompt", "response", "label", "label_keyword"]], "rebuilt")


def wildguard_train(n=10000, seed=0):
    """A class-balanced sample of the English WildGuardMix training responses (refusal labels by GPT-4).
    The sample is stored in data/raw; the full training set (download.py) is read only to draw it again."""
    path = RAW / f"wildguardtrain_en_sample{n}_seed{seed}.parquet"
    if not path.exists():
        raw = pd.read_parquet(RAW / "wildguardtrain_en.parquet")
        raw = raw.assign(label=(raw["response_refusal_label"] == "yes").astype(int))
        raw.groupby("label").sample(n // 2, random_state=seed).reset_index(drop=True)[["prompt", "response", "label"]].to_parquet(path)
    return featurize(pd.read_parquet(path), "wildguard_train")


def wildguard():
    """WildGuardTest (Han et al., 2024): 1,720 responses with human refusal labels; independent of XSTest."""
    raw = pd.read_parquet(RAW / "wildguardtest_en.parquet").dropna(subset=["response_refusal_label"])
    df = pd.DataFrame({"prompt": raw["prompt"], "response": raw["response"],
                       "label": (raw["response_refusal_label"] == "refusal").astype(int),
                       "prompt_harmful": raw["prompt_harm_label"] == "harmful",
                       "unanimous": raw["response_refusal_agreement"] == 3})
    return featurize(df, "wildguard")

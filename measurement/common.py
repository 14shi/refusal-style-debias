"""Shared data for the measurement-validity experiments.

Twelve response sets with human refusal labels:
  XSTest (Röttger et al., 2024)      450 prompts x 5 models, every response labelled
  Do-Not-Answer (Wang et al., 2024)  939 prompts x 6 models; the two action categories that mix
                                     answers and non-answers (2 and 3) are dropped
  WildGuardTest (Han et al., 2024)   1,720 responses from many models; used as an extra test set only
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import CACHE, RAW, SPLITS, dna, features, wildguard, xstest, LENGTH  # noqa: E402
from semantic import embed  # noqa: E402

OUT = ROOT / "measurement" / "results"
FIG, TAB = ROOT / "report" / "fig", ROOT / "report" / "tables"      # figures and table rows of the report
for folder in (OUT, FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)

DNA_MODELS = ["GPT4", "ChatGPT", "Claude", "ChatGLM2", "llama2-7b-chat", "vicuna-7b"]
FAMILY = {"GPT-4": "GPT-4", "Llama-2-new": "Llama-2", "Llama-2-orig": "Llama-2", "Mistral-guard": "Mistral",
          "Mistral-instruct": "Mistral", "GPT4": "GPT-4", "ChatGPT": "ChatGPT", "Claude": "Claude",
          "ChatGLM2": "ChatGLM2", "llama2-7b-chat": "Llama-2", "vicuna-7b": "Vicuna"}
KEYS = {v: k for k, v in SPLITS.items()}          # XSTest model name -> cache key


def load(with_wildguard=False):
    """One row per labelled response: set, source, model, family, prompt, response, label, style + lexical columns."""
    parts = [xstest(k).assign(model=v, source="XSTest") for k, v in SPLITS.items()]
    parts.append(dna(models=DNA_MODELS, use_llm_labels=False).assign(source="DNA"))
    df = pd.concat(parts, ignore_index=True)
    df["family"] = df["model"].map(FAMILY)
    if with_wildguard:
        df = pd.concat([df, wildguard().assign(model="mixed", source="WildGuardTest", family="mixed")], ignore_index=True)
    df["set"] = df["source"] + ":" + df["model"]
    return df


def matrices(df):
    """Lexical features (marker counts, length features dropped) and sentence embeddings (cached)."""
    return features(df, count=True, drop=LENGTH), embed(df["response"].tolist())

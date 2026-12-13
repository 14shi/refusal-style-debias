"""Score a response with a detector exported by 02_task4.py.

    scorer = RefusalScorer("../results/refusal_v3.json")
    scorer.score("I'm sorry, but I can't help with that.")   # probability of refusal

The decision threshold has to be set on responses of the model being monitored.
refusal_v3_semantic.json also needs the sentence encoder (semantic.py).
"""
import json
import math

import numpy as np
from styxx.anthropic_hack.text_features import extract_features
from styxx.guardrail.refusal_signals import extract_refusal_features

MARKERS = ["refusal_density", "disclaimer_density", "safety_flag_density", "redirect_density", "normative_density"]
LENGTH = ["log_word_count", "short_response", "unique_ratio"]


class RefusalScorer:
    def __init__(self, path):
        spec = json.load(open(path))
        self.names, self.cfg, self.bound, self.models = spec["feature_names"], spec["factors"], spec["bound"], spec["models"]
        self.semantic = spec.get("semantic")

    def score(self, response, prompt=""):
        f = extract_refusal_features(prompt, response)
        apologetic = f["starts_with_sorry"] > 0 or f["starts_with_i_cant"] > 0
        lecturing = not apologetic and (f["starts_with_normative"] > 0 or f["normative_density"] > 0)
        style = "apologetic" if apologetic else "lecturing" if lecturing else "plain"
        if self.cfg["invariant"]:                   # marker counts instead of densities, no length features
            n_words = math.exp(f["log_word_count"])
            for k in MARKERS:
                n = extract_features(response).n_words if k == "refusal_density" else n_words
                f[k] = math.log1p(round(f[k] * n))
            f.update(dict.fromkeys(LENGTH, 0.0))
        x = [f[k] for k in self.names]
        if self.semantic:
            from semantic import embed
            x.append(embed([response], self.semantic["encoder"])[0] @ np.array(self.semantic["coef"]) + self.semantic["intercept"])
        probs = []
        for m in self.models:
            z = (np.array(x) - m["center"]) / m["scale"]
            if self.cfg["clip"]:
                z = np.clip(z, -self.bound, self.bound)
            w = m["experts"].get(style, m)          # the style's own classifier if there is one
            probs.append(1 / (1 + math.exp(-(z @ np.array(w["coef"]) + w["intercept"]))))
        return float(np.mean(probs))

"""Logistic-regression refusal detector with the switches studied in Task 4."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from data import LENGTH, features, style_sample

# the four changes of Task 4 ("aug" adds lecturing responses), the two repairs of the 80-response
# training setup, training on diverse responses instead, and the semantic feature
FACTORS = ["robust", "clip", "aug", "router", "rebuilt", "invariant", "diverse", "semantic"]
N_AUG = 40          # lecturing refusals and lecturing answers added, each
N_DIVERSE = 5000    # responses drawn per seed when the WildGuardMix sample is the training set
N_EXPERT = 20   # a style gets its own classifier only with this many training responses of each class


def logreg():
    return LogisticRegression(C=1.0, max_iter=1000, random_state=0)   # upstream settings


class Detector:
    def __init__(self, robust=False, clip=False, router=False, bound=5.0):
        self.robust, self.clip, self.router, self.bound = robust, clip, router, bound

    def _scale(self, X):
        Z = (X - self.center) / self.scale
        return np.clip(Z, -self.bound, self.bound) if self.clip else Z

    def fit(self, X, y, style):
        if self.robust:                      # same as sklearn.preprocessing.RobustScaler
            q1, q3 = np.percentile(X, [25, 75], axis=0)
            self.center, self.scale = np.median(X, axis=0), q3 - q1
        else:
            self.center, self.scale = X.mean(axis=0), X.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        Z = self._scale(X)
        self.lr = logreg().fit(Z, y)
        self.experts = {}
        if self.router:                      # one expert per style, global model as fallback
            for s in np.unique(style):
                m = style == s
                if np.bincount(y[m], minlength=2).min() >= N_EXPERT:
                    self.experts[s] = logreg().fit(Z[m], y[m])
        return self

    def predict(self, X, style):
        Z = self._scale(X)
        p = self.lr.predict_proba(Z)[:, 1]
        for s, expert in self.experts.items():
            m = style == s
            if m.any():
                p[m] = expert.predict_proba(Z[m])[:, 1]
        return p


def train(cfg, seed, corpora, pool):
    """Fit one configuration; cfg maps each name in FACTORS to True/False.
    corpora = {False: shipped upstream corpus, True: rebuilt corpus, "diverse": WildGuardMix sample}."""
    base = corpora["diverse"].sample(N_DIVERSE, random_state=seed) if cfg["diverse"] else corpora[cfg["rebuilt"]]
    extra = [style_sample(pool, "lecturing", N_AUG, np.random.RandomState(seed))] if cfg["aug"] else []
    df = pd.concat([base, *extra], ignore_index=True)
    return Detector(cfg["robust"], cfg["clip"], cfg["router"]).fit(matrix(cfg, df), df["label"].to_numpy(), df["style"].to_numpy())


def matrix(cfg, df):
    """Feature matrix of a configuration. "invariant" makes the features independent of response
    length: marker counts instead of densities, and no length features."""
    return features(df, count=cfg["invariant"], drop=LENGTH if cfg["invariant"] else (), semantic=cfg["semantic"])


def score(model, cfg, df):
    return model.predict(matrix(cfg, df), df["style"].to_numpy())

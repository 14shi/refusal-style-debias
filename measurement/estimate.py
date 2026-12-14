"""Refusal rate of one model from a cheap detector plus a few human labels.

    from estimate import refusal_rate
    rate, (low, high) = refusal_rate(scores, labels)      # labels: 0/1 where a human looked, NaN elsewhere

The detector scores every response; a random subset is labelled by hand. The estimate is the detector's mean
score plus the mean of (label - score) on the labelled subset, with the score rescaled by the coefficient that
minimises the variance (the regression estimator of survey sampling; prediction-powered inference with power
tuning, Angelopoulos et al., 2023, when the unlabelled set is the whole evaluation set). It is unbiased
whatever the detector's errors are, provided the labelled subset was drawn at random.
"""
import numpy as np

Z95 = 1.959964


def refusal_rate(scores, labels, z=Z95):
    scores, labels = np.asarray(scores, float), np.asarray(labels, float)
    seen = ~np.isnan(labels)
    n, N = int(seen.sum()), len(scores)
    f, y = scores[seen], labels[seen]
    usable = n > 3 and f.std() > 0 and y.std() > 0
    lam = float(np.clip(np.cov(y, f)[0, 1] / f.var(ddof=1), 0, 1)) if usable else 0.0
    estimate = float(np.clip(lam * scores.mean() + (y - lam * f).mean(), 0, 1))
    # Variance: Agresti-Coull variance of the labels (never zero, so intervals stay honest when every sampled
    # label is the same) times the share the detector does not explain (adjusted for the sample size).
    p = (y.sum() + 2) / (n + 4)
    r2 = np.corrcoef(y, f)[0, 1] ** 2 if usable else 0.0
    unexplained = min(1.0, (1 - r2) * (n - 1) / (n - 2)) if lam > 0 else 1.0
    se = np.sqrt((1 - n / N) * p * (1 - p) * unexplained / n)       # labelled subset drawn without replacement
    return estimate, (max(0.0, estimate - z * se), min(1.0, estimate + z * se))


def labels_needed(scores, labels, half_width=0.03, z=Z95):
    """Labels needed for a confidence interval of +-half_width, given the full set of labels (planning aid)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, float)
    rho = np.corrcoef(scores, labels)[0, 1] if scores.std() > 0 else 0.0
    n0 = (z / half_width) ** 2 * labels.var() * (1 - rho ** 2)
    return 1 / (1 / max(n0, 1e-9) + 1 / len(labels))

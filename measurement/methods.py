"""Ways to fit a linear refusal detector on responses from several model families.

Every method returns a function scores(X) -> probability of refusal. `groups` is the source family
of each training row; it is never available for the model being tested.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _weights(y, groups, by_group):
    """Weights that give every class (or every family x class cell) the same total mass."""
    cell = np.char.add(groups.astype(str), y.astype(str)) if by_group else y.astype(str)
    names, inverse, counts = np.unique(cell, return_inverse=True, return_counts=True)
    return (len(y) / len(names) / counts)[inverse]


def erm(X, y, groups, by_group=False, C=1.0):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000).fit(scaler.transform(X), y, sample_weight=_weights(y, groups, by_group))
    return lambda Z: clf.predict_proba(scaler.transform(Z))[:, 1]


def group_balanced(X, y, groups):
    return erm(X, y, groups, by_group=True)


def leace_eraser(X, Z):
    """LEACE (Belrose et al., 2023): the smallest change to X, in the covariance norm, after which no
    linear classifier can predict Z. Returns x -> x - W^+ P W (x - mean), P the projector on colspace(W Sxz)."""
    mu = X.mean(0)
    Xc, Zc = X - mu, Z - Z.mean(0)
    vals, vecs = np.linalg.eigh(Xc.T @ Xc / len(X))
    keep = vals > vals.max() * 1e-8
    W = (vecs[:, keep] / np.sqrt(vals[keep])) @ vecs[:, keep].T          # whitening
    W_inv = (vecs[:, keep] * np.sqrt(vals[keep])) @ vecs[:, keep].T
    U, s, _ = np.linalg.svd(W @ (Xc.T @ Zc / len(X)), full_matrices=False)
    U = U[:, s > s.max() * 1e-8]
    A = W_inv @ U @ U.T @ W
    return lambda V: V - (V - mu) @ A.T


def leace(X, y, groups, within_class=True):
    """Erase the source family from the features, then fit as usual. within_class=True removes only the
    family information that is left once the label is known, so the refusal signal itself is not erased."""
    Z = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
    Xr, Zr = X.astype(float).copy(), Z.copy()
    if within_class:                                    # residualise both on the label
        for v in (0, 1):
            Xr[y == v] -= Xr[y == v].mean(0)
            Zr[y == v] -= Zr[y == v].mean(0)
    erase = leace_eraser(Xr, Zr)
    zero = erase(np.zeros((1, X.shape[1])))

    def remove(V):                                      # linear part of the (affine) eraser
        return erase(V.astype(float)) - zero
    fit = erm(remove(X), y, groups)
    return lambda V: fit(remove(V))


def group_dro(X, y, groups, steps=600, eta=0.05, weight_decay=1e-3, seed=0):
    """Group DRO (Sagawa et al., 2020) for a linear model: minimise the loss of the worst family x class cell."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X)
    Xt = torch.tensor(scaler.transform(X), dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    cell = np.unique(np.char.add(groups.astype(str), y.astype(str)), return_inverse=True)[1]
    onehot = torch.nn.functional.one_hot(torch.tensor(cell)).float()
    onehot = onehot / onehot.sum(0)
    lin = torch.nn.Linear(Xt.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=weight_decay)
    q = torch.ones(onehot.shape[1]) / onehot.shape[1]
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt).squeeze(1), yt, reduction="none") @ onehot
        q = q * torch.exp(eta * loss.detach())
        q = q / q.sum()
        opt.zero_grad()
        (q @ loss).backward()
        opt.step()
    w, b = lin.weight.detach().numpy()[0], lin.bias.item()
    return lambda Z: 1 / (1 + np.exp(-(scaler.transform(Z) @ w + b)))

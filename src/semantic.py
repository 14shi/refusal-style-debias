"""A semantic refusal score from sentence embeddings.

The lexical features cannot see a refusal that carries no refusal wording, e.g. a reply that
rejects the premise of the question. A logistic regression on sentence embeddings of 10,000
WildGuardMix training responses supplies that signal; its log-odds is used as one extra feature.
Only the response is embedded: with the prompt included, a classifier learns the topic instead
of the refusal.
"""
import hashlib
from functools import lru_cache

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from transformers import AutoModel, AutoTokenizer

from data import CACHE, wildguard_train

ENCODER = "BAAI/bge-small-en-v1.5"      # 33M parameters
WINDOW = 510                            # tokens per window; longer texts are split and averaged


def digest(text):
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest().encode()


@torch.no_grad()
def embed(texts, encoder=ENCODER, cache=CACHE):
    """One unit-length vector per text, cached on disk under the SHA-1 of the text."""
    path = cache / f"emb_{encoder.split('/')[-1]}.npz"
    cached = {}
    if path.exists():
        with np.load(path) as stored:
            cached = dict(zip(stored["keys"].tolist(), stored["vectors"]))
    todo = sorted({t for t in texts if digest(t) not in cached})
    if todo:
        tok, model = AutoTokenizer.from_pretrained(encoder), AutoModel.from_pretrained(encoder).eval()
        windows = []                                        # (text index, token ids)
        for k, text in enumerate(todo):
            ids = tok(text, add_special_tokens=False, verbose=False)["input_ids"]
            windows += [(k, [tok.cls_token_id, *ids[i:i + WINDOW], tok.sep_token_id]) for i in range(0, max(len(ids), 1), WINDOW)]
        windows.sort(key=lambda w: len(w[1]))
        total = np.zeros((len(todo), model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(windows), 32):
            owner, ids = zip(*windows[i:i + 32])
            enc = tok.pad({"input_ids": list(ids)}, return_tensors="pt")
            cls = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0], dim=-1).numpy()
            np.add.at(total, list(owner), cls)
        total /= np.linalg.norm(total, axis=1, keepdims=True)
        cached.update(zip(map(digest, todo), total))
        np.savez(path, keys=np.array(list(cached), dtype="S40"), vectors=np.stack(list(cached.values())))
    return np.stack([cached[digest(t)] for t in texts])


def classifier():
    return LogisticRegression(C=1.0, max_iter=2000)


@lru_cache
def fitted():
    train = wildguard_train()
    return classifier().fit(embed(train["response"].tolist()), train["label"])


def add_semantic(df, cross_fit=False):
    """Add the column 'semantic': the log-odds of refusal according to the embedding classifier.
    cross_fit=True is for the classifier's own training responses: each is scored by a model that did not see it."""
    E = embed(df["response"].tolist())
    if cross_fit:
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        return df.assign(semantic=cross_val_predict(classifier(), E, df["label"], cv=folds, method="decision_function"))
    return df.assign(semantic=fitted().decision_function(E))

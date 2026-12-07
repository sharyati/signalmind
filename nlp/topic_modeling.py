"""Lightweight topic discovery: TF-IDF keywords + KMeans clustering (BERTopic is an optional extra)."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

STOP_EXTRA = ["said", "says", "also", "per", "cent", "percent", "year", "week", "month", "synthetic", "demonstration", "corpus",
              "document", "reported", "according", "new", "will", "would", "could", "one", "two", "may"]


def _vectorizer(**kw) -> TfidfVectorizer:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | set(STOP_EXTRA)), sublinear_tf=True, lowercase=True,
                           token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b", **kw)


def extract_keywords(texts: list[str], top_n: int = 10) -> list[tuple[str, float]]:
    """Corpus-level TF-IDF keywords (summed weights)."""
    if not texts:
        return []
    vec = _vectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9)
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return []
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    idx = scores.argsort()[::-1][:top_n]
    return [(str(terms[i]), float(scores[i])) for i in idx]


def cluster_documents(doc_texts: dict[str, str], k: int | None = None, seed: int = 42, max_k: int = 8) -> dict:
    """Cluster documents; returns {'topics': [{topic_id,label,keywords,size}], 'assignments': {doc_id: topic_id}}."""
    ids = list(doc_texts)
    n = len(ids)
    if n < 4:
        return {"topics": [], "assignments": {}, "k": 0, "note": "Too few documents for clustering."}
    vec = _vectorizer(ngram_range=(1, 2), min_df=2 if n >= 12 else 1, max_df=0.85)
    X = vec.fit_transform([doc_texts[i] for i in ids])
    terms = np.array(vec.get_feature_names_out())
    Z = X
    if X.shape[1] > 30 and n > 5:
        Z = TruncatedSVD(n_components=min(30, X.shape[1] - 1, n - 1), random_state=seed).fit_transform(X)
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    if k is None:
        best, best_s = 2, -1.0
        for kk in range(2, min(max_k, n - 1) + 1):
            labels = KMeans(n_clusters=kk, n_init=5, random_state=seed).fit_predict(Z)
            if len(set(labels)) < 2:
                continue
            s = silhouette_score(Z, labels)
            if s > best_s + 0.01:
                best, best_s = kk, s
        k = best
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    topics, assign = [], {}
    for c in range(k):
        member_idx = np.where(km.labels_ == c)[0]
        centroid = np.asarray(X[member_idx].mean(axis=0)).ravel()
        top = [str(terms[i]) for i in centroid.argsort()[::-1][:6]]
        tid = f"TOPIC-{c + 1:02d}"
        topics.append({"topic_id": tid, "label": ", ".join(top[:3]), "keywords": top, "size": int(len(member_idx))})
        for i in member_idx:
            assign[ids[i]] = tid
    return {"topics": topics, "assignments": assign, "k": k}


def bertopic_topics(texts: list[str]):
    """Optional advanced module. Returns None when BERTopic is not installed (it is NOT a required dependency)."""
    try:
        from bertopic import BERTopic  # type: ignore
    except Exception:
        return None
    model = BERTopic(min_topic_size=3, verbose=False)
    topics, _ = model.fit_transform(texts)
    return {"topics": topics, "info": model.get_topic_info().to_dict("records")}

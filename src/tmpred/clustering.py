"""Representation and helpers for the clustering part."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from .config import RANDOM_STATE
from .features import NICE_COLS

# numbers and words that appear in almost every goods description
CLUSTER_STOP_WORDS = list(ENGLISH_STOP_WORDS | {"class", "classes", "included", "including", "goods", "use"})


def make_tfidf(max_features=20000):
    return TfidfVectorizer(stop_words=CLUSTER_STOP_WORDS, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
                           min_df=5, max_features=max_features, sublinear_tf=True)


class ProductRepresentation:
    """What an application protects: 45 binary Nice columns + L2-normalized SVD of the goods text, then PCA.

    The Nice columns are *not* standardized: a class present in 1% of rows would get values of ~10 and
    dominate every distance. Both blocks have length ~1 for a typical application.
    Fit on training rows only, then applied to any rows.
    """

    def __init__(self, svd_components=30, pca_variance=0.80, random_state=RANDOM_STATE):
        self.tfidf = make_tfidf()
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
        self.pca = PCA(n_components=pca_variance, random_state=random_state)

    def _blocks(self, df, fit):
        tf = self.tfidf.fit_transform(df["goods_text"]) if fit else self.tfidf.transform(df["goods_text"])
        txt = self.svd.fit_transform(tf) if fit else self.svd.transform(tf)
        return np.hstack([df[NICE_COLS].to_numpy(float), normalize(txt)])

    def fit_transform(self, df):
        return self.pca.fit_transform(self._blocks(df, fit=True))

    def transform(self, df):
        return self.pca.transform(self._blocks(df, fit=False))


def kdistance_knee(Z, min_samples):
    """Sorted distance to the `min_samples`-th neighbour and the knee of that curve (eps for DBSCAN).

    The knee is the point of the normalized curve farthest from the line joining its two ends.
    """
    from sklearn.neighbors import NearestNeighbors
    kdist = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)[0][:, -1])
    x = np.linspace(0, 1, len(kdist))
    y = (kdist - kdist.min()) / (kdist.max() - kdist.min())
    knee = int(np.argmax(np.abs(y - x)))
    return kdist, float(kdist[knee])


def top_terms(tfidf, texts, n=6):
    """Highest mean TF-IDF terms of a set of documents."""
    terms = np.array(tfidf.get_feature_names_out())
    mean = np.asarray(tfidf.transform(texts).mean(axis=0)).ravel()
    return ", ".join(terms[mean.argsort()[::-1][:n]])


def cramers_v(labels, y):
    """Chi-square p-value and Cramér's V between cluster labels and the target."""
    ct = pd.crosstab(labels, y)
    chi2, p, _, _ = chi2_contingency(ct)
    return p, float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def split_class(train, nice_class, k_range=range(2, 9), svd_components=20, sample=5000,
                random_state=RANDOM_STATE):
    """Cluster the goods text of the applications in one Nice class (training rows only).

    Returns (per-sub-group profile, summary dict, silhouette by k).
    """
    g = train[train[f"nice_{nice_class}"] == 1].reset_index(drop=True)
    tfidf = make_tfidf(max_features=10000)
    tf = tfidf.fit_transform(g["goods_text"])
    Z = normalize(TruncatedSVD(svd_components, random_state=random_state).fit_transform(tf))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(g), min(sample, len(g)), replace=False)
    sil = {k: silhouette_score(Z[idx], KMeans(k, n_init=5, random_state=random_state).fit_predict(Z)[idx])
           for k in k_range}
    k = max(sil, key=sil.get)
    g["sub"] = KMeans(k, n_init=10, random_state=random_state).fit_predict(Z)
    terms = np.array(tfidf.get_feature_names_out())
    profile = []
    for s, sg in g.groupby("sub"):
        mean_tf = np.asarray(tf[sg.index].mean(axis=0)).ravel()
        profile.append({"class": nice_class, "sub-group": s, "size": len(sg), "failure_rate": sg["failed"].mean(),
                        "top terms": ", ".join(terms[mean_tf.argsort()[::-1][:6]])})
    p, v = cramers_v(g["sub"], g["failed"])
    rates = g.groupby("sub")["failed"].mean()
    summary = {"class": nice_class, "applications": len(g), "class failure rate": g["failed"].mean(), "k": k,
               "silhouette": sil[k], "lowest sub-group rate": rates.min(), "highest sub-group rate": rates.max(),
               "chi2 p-value": p, "cramers_v": v}
    return pd.DataFrame(profile), summary, pd.Series(sil, name=nice_class)

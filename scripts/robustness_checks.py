"""Extra checks on the final run, written to outputs/.

1. Intervals for PR-AUC, Brier score and precision / recall in the top 10% and 30% of risk,
   with resampling by row, by attorney, by owner, and by owner-or-attorney components.
2. Stability of the K-Means clusters across seeds, k and filing periods.

Needs the cached features and predictions (run scripts/run_pipeline.py first).
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, average_precision_score, brier_score_loss

from tmpred import config, pipeline
from tmpred.clustering import ProductRepresentation
from tmpred.evaluation import attorney_clusters, bootstrap_ci

RUN, MODEL = "lagq_from2011", "LightGBM"
OUT = config.OUTPUTS


def top_share(frac, kind):
    def metric(y, p):
        top = np.argsort(-p)[:max(1, int(len(p) * frac))]
        return y[top].mean() if kind == "precision" else y[top].sum() / max(y.sum(), 1)
    return metric


def joint_components(owner_ids, attorney_ids):
    """Applications that share an owner or an attorney end up in the same component."""
    n = len(owner_ids)
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[owner_ids, owner_ids.max() + 1 + attorney_ids]
    a = coo_matrix((np.ones(2 * n), (rows, cols))).tocsr()
    _, labels = connected_components(a.T @ a, directed=False)
    return labels[owner_ids]


def intervals():
    proc = config.PROCESSED
    pred = pd.read_parquet(proc / f"predictions_{RUN}.parquet").query("split == 'test'")
    feats = pd.read_parquet(proc / "features_test_lagq.parquet", columns=["row_id", "attorney_name"])
    clean = pd.read_parquet(proc / "clean.parquet", columns=["row_id", "owner_he", "owner_en"])
    t = pred.merge(feats, on="row_id").merge(clean, on="row_id")
    y, p = t["failed"].to_numpy(), t[MODEL].to_numpy()

    owner = t["owner_en"].fillna("").str.strip().str.lower() + "|" + t["owner_he"].fillna("").str.strip()
    groups = {"row": None, "attorney": attorney_clusters(t["attorney_name"]),
              "owner": pd.factorize(owner)[0]}
    groups["owner or attorney"] = joint_components(groups["owner"], groups["attorney"])

    metrics = {"PR-AUC": average_precision_score, "Brier": brier_score_loss,
               "precision top 10%": top_share(0.1, "precision"), "recall top 10%": top_share(0.1, "recall"),
               "precision top 30%": top_share(0.3, "precision"), "recall top 30%": top_share(0.3, "recall")}
    rows = []
    for name, m in metrics.items():
        row = {"metric": name, "value": m(y, p)}
        for g, ids in groups.items():
            row[f"{g} low"], row[f"{g} high"] = bootstrap_ci(y, p, metric=m, groups=ids)
        rows.append(row)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "robustness_intervals.csv", index=False)
    print(table.to_string(index=False))
    sizes = np.bincount(pd.factorize(groups["owner or attorney"])[0])
    print(f"Brier of a constant prediction: {brier_score_loss(y, np.full(len(y), y.mean())):.4f}")
    print(f"largest owner-or-attorney component: {sizes.max() / len(y):.0%} of the test set")


def cluster_stability():
    feats = pipeline.load_features("lagq", "test")
    train = feats[feats["is_train"]].reset_index(drop=True)
    Z = ProductRepresentation().fit_transform(train)
    y = pd.Series(train["failed"].to_numpy())

    def fit(k, seed):
        return KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=seed).fit(Z).labels_

    base = fit(30, config.RANDOM_STATE)
    base_rate = y.groupby(base).transform("mean")
    rows = []
    for k, seed in [(30, 1), (30, 2), (30, 3), (30, 4), (20, config.RANDOM_STATE), (40, config.RANDOM_STATE)]:
        lab = fit(k, seed)
        rate = y.groupby(lab).mean()
        rows.append({"k": k, "seed": seed, "ARI vs base": adjusted_rand_score(base, lab),
                     "corr of failure rate": np.corrcoef(base_rate, y.groupby(lab).transform("mean"))[0, 1],
                     "lowest cluster rate": rate.min(), "highest cluster rate": rate.max()})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "cluster_stability.csv", index=False)
    print(table.to_string(index=False))

    year = train["filing_date"].dt.year.to_numpy()
    early = y[year <= 2011].groupby(base[year <= 2011]).mean()
    late = y[year > 2011].groupby(base[year > 2011]).mean()
    both = pd.concat([early, late], axis=1).dropna()
    print(f"cluster failure rate, 2000-2011 vs 2012-2018: Spearman {both.corr('spearman').iloc[0, 1]:.2f}")


if __name__ == "__main__":
    config.set_seeds()
    intervals()
    cluster_stability()

"""Cluster quality scores, the elbow table and PCA."""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.clustering import train_model


def scores(scaled, labels):
    """Score clustered points only. DBSCAN noise (label -1) is left out."""
    keep = labels != -1
    clusters = len(set(labels[keep]))
    result = {"Clusters": clusters, "Noise points": int((~keep).sum()),
              "Silhouette": None, "Davies-Bouldin": None, "Calinski-Harabasz": None}
    if 2 <= clusters < keep.sum():
        result["Silhouette"] = silhouette_score(scaled[keep], labels[keep])  # higher is better
        result["Davies-Bouldin"] = davies_bouldin_score(scaled[keep], labels[keep])  # lower
        result["Calinski-Harabasz"] = calinski_harabasz_score(scaled[keep], labels[keep])  # higher
    return result


def elbow_table(scaled, max_k=10):
    rows = []
    for k in range(2, min(max_k, len(scaled) - 1) + 1):
        model, labels = train_model(scaled, "K-Means", k=k)
        rows.append({"K": k, "Inertia": model.inertia_,
                     "Silhouette": scores(scaled, labels)["Silhouette"]})
    return pd.DataFrame(rows)


def pca_points(scaled, labels):
    """Compress three features to two axes, for plotting only."""
    pca = PCA(n_components=2)
    points = pd.DataFrame(pca.fit_transform(scaled), columns=["PC1", "PC2"])
    points["Cluster"] = labels.astype(str)
    loadings = pd.DataFrame(pca.components_, index=["PC1", "PC2"],
                            columns=["Recency", "Frequency", "Monetary"])
    return points, pca.explained_variance_ratio_, loadings

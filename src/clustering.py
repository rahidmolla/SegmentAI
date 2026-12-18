"""Preprocessing and the three clustering algorithms."""
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data_loader import DataError
from src.rfm import FEATURES


def make_preprocessor():
    """log1p reduces the long right tail; scaling gives features equal weight."""
    return Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])


def prepare(rfm):
    """Fit the preprocessor on the training customers."""
    if len(rfm) < 10:
        raise DataError("At least 10 customers are needed for clustering.")
    pipeline = make_preprocessor()
    scaled = pipeline.fit_transform(rfm[FEATURES])
    return pipeline, scaled


def train_model(scaled, algorithm, k=4, eps=0.5, min_samples=5):
    if algorithm != "DBSCAN" and not 2 <= k < len(scaled):
        raise DataError("K must be at least 2 and below the customer count.")
    if algorithm == "K-Means":
        # n_init=10 tries ten starting points; random_state makes it repeatable.
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
    elif algorithm == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    else:
        if eps <= 0 or min_samples < 1:
            raise DataError("eps and min_samples must be positive.")
        model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(scaled)
    return model, labels

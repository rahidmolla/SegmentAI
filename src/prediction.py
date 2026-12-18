"""Save, load and use the K-Means model."""
import math
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.data_loader import DataError
from src.insights import profile_clusters
from src.rfm import FEATURES

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "kmeans_bundle.joblib"


def save_model(rfm, pipeline, model, path=MODEL_PATH):
    bundle = {
        "pipeline": pipeline,
        "model": model,
        "profiles": profile_clusters(rfm.assign(Cluster=model.labels_)),
        "config": {"k": model.n_clusters, "features": FEATURES},
        "sklearn_version": sklearn.__version__,
    }
    path.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_model(path=MODEL_PATH):
    """Only load model files you created: joblib files can run code."""
    if not path.exists():
        raise DataError("No trained model yet. Train one in ML Segmentation.")
    try:
        bundle = joblib.load(path)
        if bundle["sklearn_version"] != sklearn.__version__:
            raise ValueError("different scikit-learn version")
    except Exception as error:
        raise DataError(f"The saved model cannot be used ({error}). Train it again.")
    return bundle


def assign_segments(rfm, bundle):
    """Use the fitted pipeline and model. Nothing is retrained."""
    result = rfm.copy()
    result["Cluster"] = bundle["model"].predict(bundle["pipeline"].transform(rfm[FEATURES]))
    result["Segment"] = result["Cluster"].map(bundle["profiles"]["Segment"])
    return result


def predict_customer(bundle, recency, frequency, monetary):
    values = [recency, frequency, monetary]
    if not all(math.isfinite(v) for v in values) or recency < 0 or frequency < 1 or monetary <= 0:
        raise DataError("Use Recency 0 or more, Frequency at least 1 and Monetary above 0.")
    customer = pd.DataFrame([values], columns=FEATURES)
    return assign_segments(customer, bundle).iloc[0]

"""End-to-end test on random made-up data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import clustering, evaluation, prediction, preprocessing, rfm


def fake_transactions(rows=600):
    random = np.random.default_rng(0)
    return pd.DataFrame({
        "InvoiceNo": random.integers(1000, 1300, rows).astype(str),
        "StockCode": "A", "Description": "Test item",
        "Quantity": random.integers(1, 20, rows),
        "InvoiceDate": pd.Timestamp("2011-01-01")
                       + pd.to_timedelta(random.integers(0, 300, rows), unit="D"),
        "UnitPrice": random.uniform(1, 30, rows),
        "CustomerID": random.integers(1, 61, rows).astype(str),
        "Country": "France",
    })


class PipelineTests(unittest.TestCase):
    def test_full_pipeline(self):
        clean, report = preprocessing.clean_data(fake_transactions())
        self.assertEqual(len(clean) + report["Rows removed"].sum(), 600)
        table = rfm.build_rfm(clean)
        self.assertAlmostEqual(table["Monetary"].sum(), clean["Revenue"].sum())
        pipeline, scaled = clustering.prepare(table)
        for name in ["K-Means", "Hierarchical", "DBSCAN"]:
            labels = clustering.train_model(scaled, name)[1]
            self.assertEqual(len(labels), len(table))
        model = clustering.train_model(scaled, "K-Means")[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            prediction.save_model(table, pipeline, model, path)
            bundle = prediction.load_model(path)
        assigned = prediction.assign_segments(table, bundle)
        self.assertTrue((assigned["Cluster"].to_numpy() == model.labels_).all())
        self.assertTrue(prediction.predict_customer(bundle, 5, 3, 200)["Segment"])

    def test_noise_only(self):
        scaled = clustering.prepare(rfm.build_rfm(preprocessing.clean_data(fake_transactions())[0]))[1]
        labels = clustering.train_model(scaled, "DBSCAN", eps=0.0001, min_samples=20)[1]
        self.assertEqual(evaluation.scores(scaled, labels)["Clusters"], 0)


if __name__ == "__main__":
    unittest.main()

# SegmentAI: Customer Segmentation and Marketing Intelligence

## Overview, problem and objectives
Treating all customers the same wastes marketing effort. This app groups e-commerce
customers by purchasing behaviour, explains the groups, assigns new profiles and
exports reports.

## Dataset
[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). Download,
unzip and upload `Online Retail.xlsx` in Data Explorer. CSV (under 200 MB) loads faster.

## Stack
Python, pandas, NumPy, scikit-learn, SciPy, Streamlit, Plotly, Matplotlib, Joblib.
(Seaborn is listed in requirements for notebook work.)

## ML workflow
Upload → validate → clean (with counts) → RFM → log1p + StandardScaler → cluster →
evaluate → name segments → save → assign.

## RFM
Recency: days since last purchase. Frequency: unique invoices. Monetary: total revenue.
Analysis date: one day after the latest purchase, or a later date you choose.

## Algorithms and evaluation
K-Means (primary, saved), Ward hierarchical, DBSCAN. Silhouette, Davies-Bouldin,
Calinski-Harabasz, elbow chart and business readability. Results depend on your data.
PCA is used only to draw the clusters.

## Features
Executive overview, data explorer, RFM analysis, ML lab, customer lookup, business
insights with CSV downloads, what-if analyzer.

## Structure
`app.py` overview, `pages/` screens, `src/` logic, `models/` saved model, `tests/`.

## Install and run
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
Test: `python -m unittest discover tests -v`

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository (data and model files are ignored).
2. At https://share.streamlit.io create an app from the repo with main file `app.py`.
3. Open it, upload the data and train K-Means. The model file is temporary there, so
   train again after a restart. Free hosting may run short of memory on large files.
The saved model is shared by all visitors of one deployment: use it as a demo only.

## Limitations and future work
- Segment names use hand-chosen rules on cluster medians.
- Non-product codes (postage, manual entries) are still counted.
- Purchases later cancelled remain, because only the cancellation rows are removed.
- Revenue assumes one currency (GBP for this dataset).
- Future: cluster stability checks, segment changes over time, per-user models.
# SegmentAI

"""Turn transactions into one row per customer."""
import pandas as pd

from src.data_loader import DataError

FEATURES = ["Recency", "Frequency", "Monetary"]


def default_analysis_date(data):
    """One day after the last purchase."""
    return data["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)


def build_rfm(data, analysis_date=None):
    if analysis_date is None:
        analysis_date = default_analysis_date(data)
    analysis_date = pd.Timestamp(analysis_date)
    if analysis_date <= data["InvoiceDate"].max().normalize():
        raise DataError("The analysis date must be after the last purchase date.")

    rfm = data.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),  # unique invoices, not rows
        Monetary=("Revenue", "sum"),
    )
    rfm["Recency"] = (analysis_date - rfm["LastPurchase"].dt.normalize()).dt.days
    return rfm[FEATURES].reset_index()

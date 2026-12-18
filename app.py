"""Executive Overview (entry point)."""
import plotly.express as px
import streamlit as st

from src import ui
from src.insights import profile_clusters

ui.setup("Executive Overview")
data = ui.need("clean")
rfm = ui.need("rfm")

columns = st.columns(4)
columns[0].metric("Customers", f"{len(rfm):,}")
columns[1].metric("Invoices", f"{data['InvoiceNo'].nunique():,}")
columns[2].metric("Revenue (£)", f"{data['Revenue'].sum():,.0f}")
columns[3].metric("Average per customer (£)", f"{rfm['Monetary'].mean():,.0f}")

customers, bundle = ui.segmented_customers()
summary = profile_clusters(customers)
summary["Segment"] = bundle["profiles"]["Segment"]
left, right = st.columns(2)
left.plotly_chart(px.pie(summary, names="Segment", values="Customers", hole=0.5,
                         title="Customers by segment"))
right.plotly_chart(px.pie(summary, names="Segment", values="Revenue", hole=0.5,
                          title="Revenue by segment"))

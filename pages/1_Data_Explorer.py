import pandas as pd
import plotly.express as px
import streamlit as st

from src import eda, ui
from src.data_loader import DataError, load_data
from src.preprocessing import clean_data
from src.rfm import build_rfm

ui.setup("Data Explorer")
day_first = st.checkbox("Dates in my CSV are day/month/year")
uploaded = st.file_uploader("Upload transaction data", type=["csv", "xlsx"])

if uploaded is not None:
    file_key = (uploaded.file_id, day_first)
    if st.session_state.get("file_key") != file_key:
        # Clear the old results so two files are never mixed.
        for key in ["raw", "clean", "report", "rfm", "file_key"]:
            st.session_state.pop(key, None)
        try:
            with st.spinner("Loading and cleaning. Excel files can take a few minutes."):
                raw = load_data(uploaded, uploaded.name)
                clean, report = clean_data(raw, day_first)
                st.session_state.update(raw=raw, clean=clean, report=report,
                                        rfm=build_rfm(clean), file_key=file_key)
        except DataError as error:
            st.error(str(error))

raw = ui.need("raw")
data = ui.need("clean")
st.subheader("Raw data preview")
st.dataframe(raw.head(100))
st.dataframe(pd.DataFrame({"Data type": raw.dtypes.astype(str), "Missing": raw.isna().sum()}))
st.subheader("Cleaning summary")
st.write(f"{len(raw):,} rows uploaded, {len(data):,} kept.")
st.dataframe(ui.need("report"), hide_index=True)

st.subheader("Exploration")
a, b, c = st.columns(3)
a.metric("Transactions (invoices)", f"{data['InvoiceNo'].nunique():,}")
b.metric("Customers", f"{data['CustomerID'].nunique():,}")
c.metric("Revenue (£)", f"{data['Revenue'].sum():,.0f}")
st.plotly_chart(px.line(eda.monthly_sales(data), x="InvoiceDate", y="Revenue",
                        title="Monthly sales (first or last month may be partial)"))
for column, title in [("Description", "Top products by revenue"),
                      ("CustomerID", "Top customers"), ("Country", "Sales by country")]:
    table = eda.top_revenue(data, column)
    figure = px.bar(table, x="Revenue", y=column, orientation="h", title=title)
    figure.update_yaxes(type="category", autorange="reversed")
    st.plotly_chart(figure)
st.plotly_chart(px.histogram(eda.invoice_values(data), x="Revenue", nbins=100,
                             log_y=True, title="Invoice values (log count)"))
st.plotly_chart(px.scatter(ui.need("rfm"), x="Frequency", y="Monetary", color="Recency",
                           log_x=True, log_y=True, title="Purchasing behaviour"))

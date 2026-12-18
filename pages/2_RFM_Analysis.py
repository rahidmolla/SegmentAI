import plotly.express as px
import streamlit as st

from src import ui
from src.rfm import FEATURES, build_rfm, default_analysis_date

ui.setup("RFM Analysis")
data = ui.need("clean")
st.write("**Recency**: days since the last purchase. **Frequency**: number of invoices. "
         "**Monetary**: total spent.")
first_allowed = default_analysis_date(data).date()
chosen = st.date_input("Analysis date", value=first_allowed, min_value=first_allowed)
rfm = build_rfm(data, chosen)
st.session_state["rfm"] = rfm

search = st.text_input("Search CustomerID").strip()
shown = rfm[rfm["CustomerID"].str.contains(search, regex=False)] if search else rfm
if shown.empty:
    st.warning("No customer matches that ID.")
st.dataframe(shown, hide_index=True)

st.subheader("Distributions and outliers")
for feature in FEATURES:
    st.plotly_chart(px.histogram(rfm, x=feature, marginal="box", title=feature))
st.write("Skewness before a log transform (0 is symmetric):")
st.dataframe(rfm[FEATURES].skew().rename("Skewness"))
st.caption("Outliers are kept because they can be your most valuable customers.")

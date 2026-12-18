import pandas as pd
import streamlit as st

from src import ui
from src.insights import RECOMMENDATIONS
from src.rfm import FEATURES

ui.setup("Customer Intelligence")
customers, bundle = ui.segmented_customers()
search = st.text_input("CustomerID", value=customers["CustomerID"].iloc[0]).strip()
match = customers[customers["CustomerID"] == search]
if match.empty:
    st.warning("Customer not found.")
    st.stop()
customer = match.iloc[0]
st.subheader(f"{customer['Segment']} (cluster {customer['Cluster']})")
peers = customers[customers["Cluster"] == customer["Cluster"]]
st.dataframe(pd.DataFrame({
    "This customer": customer[FEATURES].astype(float),
    "Cluster average": peers[FEATURES].mean(),
}))
st.info(RECOMMENDATIONS[customer["Segment"]])

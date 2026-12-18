import streamlit as st

from src import ui
from src.data_loader import DataError
from src.insights import RECOMMENDATIONS
from src.prediction import predict_customer

ui.setup("What-if Analyzer")
bundle = ui.saved_model()
recency = st.number_input("Recency (days)", min_value=0, value=30)
frequency = st.number_input("Frequency (invoices)", min_value=1, value=3)
monetary = st.number_input("Monetary (£)", min_value=0.01, value=500.0)

if st.button("Assign segment"):
    try:
        result = predict_customer(bundle, recency, frequency, monetary)
    except DataError as error:
        st.error(str(error))
    else:
        st.subheader(f"{result['Segment']} (cluster {result['Cluster']})")
        st.write(f"Recency {recency} days, {frequency} invoices, £{monetary:,.2f} spent.")
        st.write("Averages of this cluster when the model was trained:")
        st.dataframe(bundle["profiles"].loc[[result["Cluster"]]])
        st.info(RECOMMENDATIONS[result["Segment"]])

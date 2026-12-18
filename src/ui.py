"""Small helpers shared by the pages."""
import streamlit as st

from src.data_loader import DataError
from src.prediction import assign_segments, load_model

CSS = """<style>
[data-testid="stMetric"] {background:#132445; border:1px solid #27406F;
  border-radius:10px; padding:14px 18px;}
</style>"""


def setup(title):
    st.set_page_config(page_title=f"{title} · SegmentAI", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)


def need(key):
    if key not in st.session_state:
        st.info("Upload a transaction file in Data Explorer first.")
        st.stop()
    return st.session_state[key]


def saved_model():
    try:
        return load_model()
    except DataError as error:
        st.info(str(error))
        st.stop()


def segmented_customers():
    rfm = need("rfm")
    bundle = saved_model()
    return assign_segments(rfm, bundle), bundle

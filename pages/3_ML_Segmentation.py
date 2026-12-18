import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage

from src import evaluation, ui
from src.clustering import prepare, train_model
from src.data_loader import DataError
from src.insights import profile_clusters
from src.prediction import save_model

ui.setup("ML Segmentation Lab")
rfm = ui.need("rfm")
try:
    pipeline, scaled = prepare(rfm)
    algorithm = st.selectbox("Algorithm", ["K-Means", "Hierarchical", "DBSCAN"])
    k = st.slider("Number of clusters (K-Means, Hierarchical)", 2, min(10, len(rfm) - 1), 4)
    eps = st.slider("DBSCAN eps (neighbourhood radius)", 0.1, 2.0, 0.5)
    min_samples = st.slider("DBSCAN min_samples", 2, 30, 5)

    if st.button("Show elbow and silhouette charts"):
        with st.spinner("Testing values of K"):
            table = evaluation.elbow_table(scaled)
        st.plotly_chart(px.line(table, x="K", y="Inertia", markers=True, title="Elbow method"))
        st.plotly_chart(px.line(table, x="K", y="Silhouette", markers=True, title="Silhouette"))
        st.write("Choose K near the bend with a good silhouette. K=2 can score well "
                 "but may be too broad for marketing.")

    if st.button("Train selected model"):
        with st.spinner("Training"):
            model, labels = train_model(scaled, algorithm, k, eps, min_samples)
        result = evaluation.scores(scaled, labels)
        st.dataframe(pd.DataFrame([result], index=[algorithm]))
        if result["Clusters"] == 0:
            st.warning("Every point is noise. Increase eps or lower min_samples.")
        points, ratio, loadings = evaluation.pca_points(scaled, labels)
        st.plotly_chart(px.scatter(points, x="PC1", y="PC2", color="Cluster",
                                   title="PCA view (-1 means noise)"))
        st.write(f"PC1 explains {ratio[0]:.1%} and PC2 {ratio[1]:.1%} of the variation. "
                 "Each is a weighted mix of the scaled features:")
        st.dataframe(loadings)
        st.dataframe(rfm.assign(Cluster=labels), hide_index=True)
        if algorithm == "K-Means":
            save_model(rfm, pipeline, model)
            st.success("Model saved.")
            st.dataframe(profile_clusters(rfm.assign(Cluster=labels)))
        if algorithm == "DBSCAN":
            st.info("DBSCAN finds dense areas, so you do not choose the cluster count "
                    "and isolated customers become noise.")

    if st.button("Compare all three"):
        rows = {}
        for name in ["K-Means", "Hierarchical", "DBSCAN"]:
            labels = train_model(scaled, name, k, eps, min_samples)[1]
            rows[name] = evaluation.scores(scaled, labels)
        st.dataframe(pd.DataFrame(rows).T)
        st.caption("Silhouette and Calinski-Harabasz: higher is better. Davies-Bouldin: "
                   "lower. DBSCAN scores skip noise, so compare with care.")

    if algorithm == "Hierarchical":
        sample = pd.DataFrame(scaled).sample(min(100, len(scaled)), random_state=42)
        figure, axis = plt.subplots(figsize=(10, 4))
        dendrogram(linkage(sample, method="ward"), no_labels=True, ax=axis)
        axis.set_title("Dendrogram (random sample of up to 100 customers)")
        st.pyplot(figure)
        plt.close(figure)
except DataError as error:
    st.error(str(error))

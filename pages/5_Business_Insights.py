import plotly.express as px
import streamlit as st

from src import ui
from src.insights import RECOMMENDATIONS, profile_clusters

ui.setup("Business Insights")
customers, bundle = ui.segmented_customers()
summary = profile_clusters(customers)
summary["Segment"] = bundle["profiles"]["Segment"]
summary["Recommendation"] = summary["Segment"].map(RECOMMENDATIONS)
st.dataframe(summary)
st.plotly_chart(px.bar(summary, x="Segment", y=["Customer %", "Revenue %"], barmode="group"))
st.caption("These are business recommendations, not predictions of future behaviour.")

ranked = customers.sort_values("Monetary", ascending=False)
top_fifth = ranked.head(max(1, len(ranked) // 5))
share = top_fifth["Monetary"].sum() / ranked["Monetary"].sum()
st.metric("Revenue from the top 20% of customers", f"{share:.1%}")

lists = {
    "High-value customers (top 10%)": ranked.head(max(1, len(ranked) // 10)),
    "At-risk customers": ranked[ranked["Segment"] == "At-Risk Customers"],
    "All customers with segments": ranked,
}
for title, table in lists.items():
    st.subheader(f"{title}: {len(table):,}")
    st.dataframe(table.head(100), hide_index=True)
    st.download_button(f"Download {title}", table.to_csv(index=False),
                       file_name=title.split()[0].lower() + ".csv", mime="text/csv")
st.download_button("Download segment summary", summary.to_csv(), "segments.csv", "text/csv")

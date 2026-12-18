"""Name clusters from their real statistics and suggest actions."""
RECOMMENDATIONS = {
    "Champions": "Offer early access and loyalty rewards; ask for referrals.",
    "Loyal Customers": "Cross-sell related products and offer membership benefits.",
    "Potential Loyalists": "Encourage the next order with onboarding and product suggestions.",
    "At-Risk Customers": "Send a win-back message with a time-limited offer.",
    "Low-Engagement Customers": "Use low-cost campaigns and limit discount spending.",
}


def position(values, point):
    """Where a value sits among all customers, from 0 to 1 (ties count half)."""
    return ((values < point).mean() + (values <= point).mean()) / 2


def segment_name(rfm, members):
    typical = members[["Recency", "Frequency", "Monetary"]].median()
    recent = 1 - position(rfm["Recency"], typical["Recency"])  # fewer days is better
    value = (position(rfm["Frequency"], typical["Frequency"])
             + position(rfm["Monetary"], typical["Monetary"])) / 2
    # These cut-offs are business rules, not something the model learned.
    if recent >= 0.6 and value >= 0.7:
        return "Champions"
    if value >= 0.6 and recent >= 0.4:
        return "Loyal Customers"
    if value >= 0.5:
        return "At-Risk Customers"
    if recent >= 0.5:
        return "Potential Loyalists"
    return "Low-Engagement Customers"


def profile_clusters(rfm):
    """One row per cluster. rfm needs a Cluster column."""
    table = rfm.groupby("Cluster").agg(
        Customers=("CustomerID", "count"), Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"), Monetary=("Monetary", "mean"),
        Revenue=("Monetary", "sum"))
    table["Customer %"] = 100 * table["Customers"] / len(rfm)
    table["Revenue %"] = 100 * table["Revenue"] / rfm["Monetary"].sum()
    table["Segment"] = [segment_name(rfm, rfm[rfm["Cluster"] == c]) for c in table.index]
    return table

"""Summary tables used by the charts."""


def monthly_sales(data):
    month = data["InvoiceDate"].dt.strftime("%Y-%m")
    return data.groupby(month)["Revenue"].sum().reset_index()


def top_revenue(data, column, count=10):
    """Biggest groups by revenue, for products, customers or countries."""
    totals = data.groupby(column)["Revenue"].sum()
    return totals.sort_values(ascending=False).head(count).reset_index()


def invoice_values(data):
    return data.groupby("InvoiceNo")["Revenue"].sum().reset_index()

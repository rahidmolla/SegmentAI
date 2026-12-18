"""Clean raw transactions and count what each step removes."""
import pandas as pd

from src.data_loader import DataError


def clean_data(raw, day_first=False):
    data = raw.copy()  # never change the uploaded data
    steps = []

    def keep(step_name, rows_to_keep):
        nonlocal data
        steps.append({"Step": step_name, "Rows removed": int((~rows_to_keep).sum())})
        data = data[rows_to_keep]

    keep("Duplicate rows", ~data.duplicated())
    keep("Missing CustomerID", data["CustomerID"].notna())
    # Cancelled invoice numbers start with C.
    keep("Cancelled invoices", ~data["InvoiceNo"].astype(str).str.upper().str.startswith("C"))

    # Text that is not a number or date becomes empty, then is removed.
    data = data.assign(
        Quantity=pd.to_numeric(data["Quantity"], errors="coerce"),
        UnitPrice=pd.to_numeric(data["UnitPrice"], errors="coerce"),
        InvoiceDate=pd.to_datetime(data["InvoiceDate"], errors="coerce", dayfirst=day_first),
    )
    keep("Invalid or non-positive quantity/price", (data["Quantity"] > 0) & (data["UnitPrice"] > 0))
    keep("Invalid date", data["InvoiceDate"].notna())

    if data.empty:
        raise DataError("No valid rows are left after cleaning.")
    data = data.assign(
        CustomerID=data["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True),
        Revenue=data["Quantity"] * data["UnitPrice"],
    )
    return data, pd.DataFrame(steps)

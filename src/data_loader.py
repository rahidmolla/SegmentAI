"""Load a transaction file and check that it has the columns we need.

This module only LOADS and CHECKS data. Cleaning happens in Stage 2,
so that every removed row can be counted and shown to the user.
"""
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]

# These are labels, not numbers. Reading them as text keeps the "C" in
# cancelled invoices and stops CustomerID 17850 from becoming 17850.0.
TEXT_COLUMNS = ["InvoiceNo", "StockCode", "CustomerID"]


class DataError(ValueError):
    """A problem with the file that we can explain to the user."""


def find_text_columns(column_names):
    """Map each label column, as spelled in the file, to the text type."""
    text_names = [name.lower() for name in TEXT_COLUMNS]
    text_types = {}
    for column in column_names:
        if str(column).strip().lower() in text_names:
            text_types[column] = str
    return text_types


def read_csv_file(file):
    """Read a CSV, trying the encodings commonly used for this dataset."""
    # latin-1 comes last because it accepts any byte.
    for encoding in ["utf-8-sig", "cp1252", "latin-1"]:
        try:
            # First read only the header, to learn how columns are spelled.
            file.seek(0)
            header = pd.read_csv(file, encoding=encoding, nrows=0)
            file.seek(0)
            return pd.read_csv(
                file,
                encoding=encoding,
                dtype=find_text_columns(header.columns),
                low_memory=False,
            )
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise DataError("The file is empty.")
        except pd.errors.ParserError:
            raise DataError("This is not a valid comma-separated CSV file.")
    raise DataError("The text encoding of this file could not be read.")


def read_excel_file(file):
    """Read the first sheet of an Excel file (the UCI download is .xlsx)."""
    try:
        file.seek(0)
        header = pd.read_excel(file, nrows=0)
        file.seek(0)
        return pd.read_excel(file, dtype=find_text_columns(header.columns))
    except Exception as error:
        raise DataError(f"The Excel file could not be read: {error}")


def standardise_column_names(data):
    """Accept ' customerid ' or 'CUSTOMERID' and rename it to 'CustomerID'."""
    correct_names = {name.lower(): name for name in REQUIRED_COLUMNS}
    new_names = {}
    for column in data.columns:
        key = str(column).strip().lower()
        if key in correct_names:
            new_names[column] = correct_names[key]
    return data.rename(columns=new_names)


def validate_data(data):
    """Raise DataError if the table cannot be used."""
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise DataError("Missing required columns: " + ", ".join(missing))
    if data.columns.duplicated().any():
        raise DataError("Some column names appear more than once.")
    if len(data) == 0:
        raise DataError("The file has column names but no data rows.")


def load_data(file, filename):
    """Load an open (binary) CSV or Excel file and validate it."""
    extension = Path(filename).suffix.lower()
    if extension == ".csv":
        data = read_csv_file(file)
    elif extension == ".xlsx":
        data = read_excel_file(file)
    else:
        raise DataError("Please upload a .csv or .xlsx file.")

    data = standardise_column_names(data)
    validate_data(data)
    return data

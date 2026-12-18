"""Run with: python -m unittest discover tests -v"""
import io
import unittest

from src.data_loader import DataError, load_data

HEADER = "InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n"
# Made-up rows used only to test the code, never shown in the app.
ROW = "C100,A1,Test item,-1,2011-01-05 10:00,2.5,17850,France\n"


def load_text(text, filename="test.csv", encoding="utf-8"):
    return load_data(io.BytesIO(text.encode(encoding)), filename)


class DataLoaderTests(unittest.TestCase):
    def test_valid_file_keeps_labels_as_text(self):
        data = load_text(HEADER + ROW)
        self.assertEqual(data.loc[0, "InvoiceNo"], "C100")
        self.assertEqual(data.loc[0, "CustomerID"], "17850")

    def test_column_names_ignore_case(self):
        data = load_text(HEADER.upper() + ROW)
        self.assertEqual(data.loc[0, "CustomerID"], "17850")

    def test_windows_encoding(self):
        data = load_text(HEADER + ROW.replace("Test item", "£ item"), encoding="cp1252")
        self.assertEqual(data.loc[0, "Description"], "£ item")

    def test_bad_files_are_rejected(self):
        for text, name in [("", "a.csv"), (HEADER, "a.csv"), ("x,y\n1,2\n", "a.csv"),
                           (HEADER + ROW, "a.txt"), ("not excel", "a.xlsx")]:
            with self.subTest(name=name, text=text[:20]):
                with self.assertRaises(DataError):
                    load_text(text, name)

    def test_excel_file(self):
        import pandas as pd
        buffer = io.BytesIO()
        table = load_text(HEADER + ROW)
        table["CustomerID"] = 17850  # Excel stores it as a number
        table.to_excel(buffer, index=False)
        data = load_data(buffer, "test.xlsx")
        self.assertEqual(data.loc[0, "CustomerID"], "17850")


if __name__ == "__main__":
    unittest.main()

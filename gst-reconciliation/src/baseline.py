"""
Step 2 — baseline: exact match on (GSTIN, invoice number, invoice value). What a VLOOKUP in Excel does.

Run:  ..\\.venv\\Scripts\\python baseline.py      (from src/)
"""
import pandas as pd

from common import load, recall_by_scenario, score


def exact_match(books: pd.DataFrame, g2b: pd.DataFrame) -> set[tuple[str, str]]:
    keys = ["supplier_gstin", "invoice_no", "invoice_value"]
    m = books[["book_id", *keys]].merge(g2b[["g2b_id", *keys]], on=keys)
    m = m.drop_duplicates("book_id").drop_duplicates("g2b_id")
    return set(zip(m.book_id, m.g2b_id))


if __name__ == "__main__":
    books, g2b, truth = load("test")
    pred = exact_match(books, g2b)
    s = score(pred, truth)
    print(f"Exact match: precision {s['precision']:.1%}  recall {s['recall']:.1%}  F1 {s['f1']:.3f}")
    print(recall_by_scenario(pred, truth).map("{:.0%}".format).to_string())

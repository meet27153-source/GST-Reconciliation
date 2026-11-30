"""
Step 3 — rules only: same GSTIN + same *normalised* invoice number, amount within tolerance.

This is the strongest thing you can do without ML, and it is fully explainable to a CA.
Each book invoice is matched to at most one GSTR-2B record (closest amount, then closest date).
"""
from __future__ import annotations

import pandas as pd

from common import norm_invoice_no

AMOUNT_TOLERANCE = 1.0  # rupees


def rules_match(books: pd.DataFrame, g2b: pd.DataFrame, tolerance: float | None = AMOUNT_TOLERANCE) -> set[tuple[str, str]]:
    b = books.assign(key=books.invoice_no.map(norm_invoice_no))
    g = g2b.assign(key=g2b.invoice_no.map(norm_invoice_no))
    cand = b.merge(g, on=["supplier_gstin", "key"], suffixes=("_b", "_g"))
    cand["amt_diff"] = (cand.invoice_value_b - cand.invoice_value_g).abs()
    cand["date_diff"] = (cand.invoice_date_b - cand.invoice_date_g).dt.days.abs()
    if tolerance is not None:
        cand = cand[cand.amt_diff <= tolerance]

    # one-to-one: best candidates first, each record used once
    cand = cand.sort_values(["amt_diff", "date_diff"])
    used_b, used_g, pairs = set(), set(), set()
    for bid, gid in zip(cand.book_id, cand.g2b_id):
        if bid not in used_b and gid not in used_g:
            pairs.add((bid, gid))
            used_b.add(bid)
            used_g.add(gid)
    return pairs

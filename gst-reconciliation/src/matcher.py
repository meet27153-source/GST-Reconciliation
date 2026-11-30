"""
Steps 4–5 — ML matcher.

  1. candidates()  : pair every book invoice with GSTR-2B records of the same supplier PAN within MAX_DATE_GAP
                     days ("blocking" — keeps the pair count small and rules out impossible matches).
                     PAN, not GSTIN, so a supplier filing from its other-state branch is still found.
  2. features()    : similarity measures for each pair
  3. a classifier (trained in train.py) gives P(same invoice) per pair
  4. assign()      : one-to-one assignment, highest probability first
  5. bucket()      : turn the result into what a CA acts on

Limitation (by design): a GSTIN typo in the books will block the true pair. Real GSTINs carry a check
digit, so validate_gstin() flags those for correction instead of guessing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from common import norm_invoice_no, validate_gstin

MAX_DATE_GAP = 60  # days
AUTO_MATCH = 0.90  # P >= this -> matched without review
REVIEW = 0.50      # REVIEW <= P < AUTO_MATCH -> probable match, CA should check

FEATURES = [
    "same_gstin", "key_equal", "invno_ratio", "invno_partial", "digits_equal",
    "amt_abs_diff", "amt_rel_diff", "amt_within_1", "taxable_rel_diff", "gst_double_counted",
    "date_diff", "date_diff_signed",
    "amt_rank_b", "invno_rank_b", "amt_rank_g", "invno_rank_g", "n_cand_b",
]

def candidates(books: pd.DataFrame, g2b: pd.DataFrame) -> pd.DataFrame:
    cols = ["supplier_gstin", "invoice_no", "invoice_date", "taxable_value", "invoice_value"]
    b = books[["book_id", *cols]].assign(pan=books.supplier_gstin.str[2:12])
    g = g2b[["g2b_id", *cols]].assign(pan=g2b.supplier_gstin.str[2:12])
    c = b.merge(g, on="pan", suffixes=("_b", "_g"))
    c = c[(c.invoice_date_b - c.invoice_date_g).dt.days.abs() <= MAX_DATE_GAP]
    return c.reset_index(drop=True)


def _digits(s: str) -> str:
    return "".join(ch for ch in str(s) if ch.isdigit()).lstrip("0")


def features(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    kb = c.invoice_no_b.map(norm_invoice_no)
    kg = c.invoice_no_g.map(norm_invoice_no)
    raw_b = c.invoice_no_b.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    raw_g = c.invoice_no_g.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)

    c["same_gstin"] = (c.supplier_gstin_b == c.supplier_gstin_g).astype(int)
    c["key_equal"] = (kb == kg).astype(int)
    c["invno_ratio"] = [fuzz.ratio(x, y) / 100 for x, y in zip(kb, kg)]
    c["invno_partial"] = [fuzz.partial_ratio(x, y) / 100 for x, y in zip(raw_b, raw_g)]
    c["digits_equal"] = (c.invoice_no_b.map(_digits) == c.invoice_no_g.map(_digits)).astype(int)

    vb, vg = c.invoice_value_b, c.invoice_value_g
    c["amt_abs_diff"] = (vb - vg).abs()
    c["amt_rel_diff"] = c.amt_abs_diff / np.maximum(np.maximum(vb.abs(), vg.abs()), 1)
    c["amt_within_1"] = (c.amt_abs_diff <= 1).astype(int)
    tb, tg = c.taxable_value_b, c.taxable_value_g
    c["taxable_rel_diff"] = (tb - tg).abs() / np.maximum(np.maximum(tb.abs(), tg.abs()), 1)
    ratio = vb / vg.replace(0, np.nan)
    c["gst_double_counted"] = (((ratio - 1.18).abs() < 0.01) | ((1 / ratio - 1.18).abs() < 0.01)).fillna(False).astype(int)

    days = (c.invoice_date_b - c.invoice_date_g).dt.days
    c["date_diff"] = days.abs()
    c["date_diff_signed"] = days

    # how does this pair compare with the other options for the same record? (1 = best)
    c["amt_rank_b"] = c.groupby("book_id").amt_abs_diff.rank(method="min")
    c["invno_rank_b"] = c.groupby("book_id").invno_ratio.rank(method="min", ascending=False)
    c["amt_rank_g"] = c.groupby("g2b_id").amt_abs_diff.rank(method="min")
    c["invno_rank_g"] = c.groupby("g2b_id").invno_ratio.rank(method="min", ascending=False)
    c["n_cand_b"] = c.groupby("book_id").g2b_id.transform("count")
    return c


def label(c: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    t = truth.dropna(subset=["book_id", "g2b_id"])
    real = set(zip(t.book_id, t.g2b_id))
    return np.array([(b, g) in real for b, g in zip(c.book_id, c.g2b_id)], dtype=int)


def assign(c: pd.DataFrame, prob: np.ndarray, min_prob: float = REVIEW) -> pd.DataFrame:
    """Greedy one-to-one: take the most confident pair, remove both records, repeat."""
    c = c.assign(prob=prob)
    c = c[c.prob >= min_prob].sort_values("prob", ascending=False)
    used_b, used_g, keep = set(), set(), []
    for i, bid, gid in zip(c.index, c.book_id, c.g2b_id):
        if bid not in used_b and gid not in used_g:
            keep.append(i)
            used_b.add(bid)
            used_g.add(gid)
    return c.loc[keep]


def match(books: pd.DataFrame, g2b: pd.DataFrame, model) -> pd.DataFrame:
    c = features(candidates(books, g2b))
    if c.empty:
        return c.assign(prob=[])
    return assign(c, model.predict_proba(c[FEATURES])[:, 1])


MIN_INVNO_SIMILARITY = 0.6


def _numbers_agree(r) -> bool:
    """Same normalised number, or close enough to be a typo/format change (e.g. 115 vs 151)."""
    return bool(r.key_equal) or r.invno_ratio >= MIN_INVNO_SIMILARITY


def bucket(books: pd.DataFrame, g2b: pd.DataFrame, matched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The CA-facing result: what to do with each invoice."""
    m = matched.copy()
    m["difference"] = (m.invoice_value_b - m.invoice_value_g).round(2)

    def reason(r) -> str:
        bits = []
        if r.supplier_gstin_b != r.supplier_gstin_g:
            bits.append(f"supplier filed under another GSTIN of the same PAN ({r.supplier_gstin_g})")
        if not _numbers_agree(r):
            bits.append(f"invoice numbers unrelated ({r.invoice_no_b} vs {r.invoice_no_g}) — "
                        "matched on supplier, amount and date only")
        elif r.invoice_no_b != r.invoice_no_g:
            bits.append(f"invoice no differs ({r.invoice_no_b} vs {r.invoice_no_g})")
        if abs(r.difference) > 1:
            bits.append(f"amount differs by ₹{r.difference:,.2f}"
                        + (" — GST may be counted twice" if r.gst_double_counted else ""))
        elif abs(r.difference) > 0:
            bits.append("rounding difference")
        if r.date_diff:
            bits.append(f"dates {int(r.date_diff)} day(s) apart")
        return "; ".join(bits) or "exact"

    m["reason"] = m.apply(reason, axis=1) if len(m) else []
    m["confidence"] = (m.prob * 100).round(1)
    m["supplier_gstin"] = m.supplier_gstin_b
    cols = ["book_id", "g2b_id", "supplier_gstin", "invoice_no_b", "invoice_no_g", "invoice_date_b",
            "invoice_date_g", "invoice_value_b", "invoice_value_g", "difference", "confidence", "reason"]
    m = m[cols]

    # Never auto-accept a pair whose invoice numbers don't resemble each other, however confident the
    # model is: amount + date alone can coincide, and a CA must see these.
    agree = matched.apply(_numbers_agree, axis=1).values if len(matched) else np.array([], dtype=bool)
    sure = (matched.prob.values >= AUTO_MATCH) & agree
    small = m.difference.abs().values <= 1
    unmatched_b = books[~books.book_id.isin(m.book_id)]
    # an unmatched entry with the same supplier PAN + invoice number as another book entry was booked twice
    ident = books.supplier_gstin.str[2:12] + "|" + books.invoice_no.map(norm_invoice_no)
    dup = unmatched_b.book_id.isin(books.book_id[ident.duplicated(keep=False)]).values
    bad_gstin = ~unmatched_b.supplier_gstin.map(validate_gstin).values & ~dup
    return {
        "Matched": m[sure & small],
        "Matched - amount differs": m[sure & ~small],
        "Probable - review": m[~sure],
        "Missing in GSTR-2B": unmatched_b[~bad_gstin & ~dup], # ITC at risk: follow up with supplier
        "Duplicate in books": unmatched_b[dup],                # booked twice: reverse the extra entry
        "Invalid GSTIN in books": unmatched_b[bad_gstin],      # typo in our books: fix, then re-run
        "Missing in books": g2b[~g2b.g2b_id.isin(m.g2b_id)],   # possible unbooked purchase / unclaimed ITC
    }

"""Unit tests for the pieces a CA would most need to trust. Run: .venv\\Scripts\\python -m pytest -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import norm_invoice_no, validate_gstin  # noqa: E402
from matcher import assign  # noqa: E402
from report import parse_dates, prepare  # noqa: E402


@pytest.mark.parametrize("raw, key", [
    ("INV/0123", "123"), ("INV-0123", "123"), ("inv0123", "123"), ("123", "123"), (" INV/0123 ", "123"),
    ("045/26-27", "45"), ("045-26-27", "45"), ("45", "45"),
    ("RR-2026-00045", "202600045"), ("RR/2026/00045", "202600045"),
])
def test_invoice_number_variants_share_a_key(raw, key):
    assert norm_invoice_no(raw) == key


def test_different_invoices_keep_different_keys():
    assert norm_invoice_no("INV/0123") != norm_invoice_no("INV/0124")


def test_gstin_check_digit():
    assert validate_gstin("27AAPFU0939F1ZV")          # well-known valid sample GSTIN
    assert not validate_gstin("27AAPFU0939F1ZW")      # wrong check digit
    assert not validate_gstin("27AAPFU0939F1Z")       # too short
    assert not validate_gstin("")


def test_dates_iso_and_indian_formats_in_one_column():
    got = parse_dates(pd.Series(["2026-04-03", "28-05-2026", "01/06/2026"])).dt.date.astype(str).tolist()
    assert got == ["2026-04-03", "2026-05-28", "2026-06-01"]


def test_unreadable_date_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        parse_dates(pd.Series(["2026-04-03", "not a date"]))


def test_missing_column_is_reported():
    with pytest.raises(ValueError, match="invoice_value"):
        prepare(pd.DataFrame({"supplier_gstin": [], "invoice_no": [], "invoice_date": [], "taxable_value": []}),
                "book_id", "B")


def test_invoice_value_is_computed_from_taxes_when_no_total_column():
    df = pd.DataFrame({"gstin": ["27AAPFU0939F1ZV"], "invoiceNo": ["INV-1"], "invoiceDate": ["2026-04-03"],
                       "taxableValue": ["1000"], "igst": ["180"], "cgst": ["0"], "sgst": ["0"]})
    assert prepare(df, "g2b_id", "G").invoice_value.iloc[0] == 1180.0


def test_empty_template_gives_a_clear_message():
    df = pd.DataFrame({"GSTIN": ["[ ]"], "Supplier invoice No.": ["[ ]"], "Invoice date": ["[ ]"],
                       "Taxable value (Rs)": ["[ ]"], "Total (Rs)": ["=G2+H2+I2+J2+K2"]})
    with pytest.raises(ValueError, match="empty template"):
        prepare(df, "book_id", "B", "Purchase register")


def test_assignment_is_one_to_one_and_prefers_confident_pairs():
    c = pd.DataFrame({"book_id": ["B1", "B1", "B2"], "g2b_id": ["G1", "G2", "G1"]})
    out = assign(c, [0.95, 0.60, 0.90])
    assert set(zip(out.book_id, out.g2b_id)) == {("B1", "G1")}   # G1 can't be reused by B2


def test_low_probability_pairs_are_not_matched():
    c = pd.DataFrame({"book_id": ["B1"], "g2b_id": ["G1"]})
    assert assign(c, [0.2]).empty

"""
Step 7 — CA-facing reconciliation workbook.

Run (from src/):
  ..\\.venv\\Scripts\\python report.py                                   # uses data/test
  ..\\.venv\\Scripts\\python report.py BOOKS.csv GSTR2B.csv out.xlsx    # your own files

Required columns in both files:
  supplier_gstin, invoice_no, invoice_date, taxable_value, invoice_value
  (books also need book_id, GSTR-2B needs g2b_id — added automatically if absent)
"""
from __future__ import annotations

import re
import sys
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd

from common import DATA_DIR, MODEL_PATH, ROOT, load_books, load_g2b
from matcher import bucket, match

REQUIRED = ["supplier_gstin", "invoice_no", "invoice_date", "taxable_value", "invoice_value"]

ACTIONS = {
    "Matched": "No action — claim ITC.",
    "Matched - amount differs": "Check the invoice copy; ask supplier to amend or correct your books.",
    "Probable - review": "Likely the same invoice — confirm manually.",
    "Missing in GSTR-2B": "ITC at risk — follow up with supplier to file.",
    "Duplicate in books": "Same supplier + invoice no booked twice — reverse the extra entry; don't claim ITC twice.",
    "Invalid GSTIN in books": "GSTIN in your books is mistyped — fix and re-run.",
    "Missing in books": "On the portal but not booked — check for an unrecorded purchase.",
}


# Header names seen in GST portal, Tally and common ERP exports -> our column names.
# Keys are compared after lowercasing and removing everything except letters/digits.
COLUMN_ALIASES = {
    "supplier_gstin": ["suppliergstin", "gstinofsupplier", "gstinofthesupplier", "gstin", "gstinuin",
                       "gstinuinofsupplier", "partygstin", "partygstinuin", "suppliergstinuin"],
    "invoice_no": ["invoiceno", "invoicenumber", "invno", "billno", "billnumber", "supplierinvoiceno",
                   "supplierinvoicenumber", "documentnumber", "docno", "vouchersupplierinvoiceno"],
    "invoice_date": ["invoicedate", "billdate", "documentdate", "docdate", "supplierinvoicedate"],
    "taxable_value": ["taxablevalue", "taxablevaluers", "taxableamount", "taxableamt", "assessablevalue"],
    "invoice_value": ["invoicevalue", "invoicevaluers", "invoiceamount", "totalinvoicevalue", "billamount",
                      "billvalue", "grossamount", "totalvalue", "total", "totalrs", "totalamount", "totalamountrs"],
}

# Tax columns: used to work out the invoice value when a file only has taxable value + taxes
TAX_ALIASES = {
    "igst": ["igst", "igstrs", "integratedtax", "integratedtaxrs", "igstamount"],
    "cgst": ["cgst", "cgstrs", "centraltax", "centraltaxrs", "cgstamount"],
    "sgst": ["sgst", "sgstrs", "stateuttax", "stateuttaxrs", "statetax", "utgst", "sgstutgst", "sgstamount"],
    "cess": ["cess", "cessrs", "cessamount"],
}

PLACEHOLDER = re.compile(r"^\s*(\[\s*\]|-+|n/?a|nil|none)?\s*$", re.IGNORECASE)  # "", "[ ]", "-", "NA"


def add_invoice_value_from_taxes(df: pd.DataFrame) -> pd.DataFrame:
    """No total column? invoice value = taxable value + IGST + CGST + SGST + cess (whichever are present)."""
    if "invoice_value" in df.columns or "taxable_value" not in df.columns:
        return df
    cleaned = {_clean_header(c): c for c in df.columns}
    tax_cols = [cleaned[a] for aliases in TAX_ALIASES.values() for a in aliases if a in cleaned]
    if not tax_cols:
        return df  # nothing to compute from; the missing-column error will explain
    total = to_number(df["taxable_value"])
    for c in dict.fromkeys(tax_cols):
        total = total + to_number(df[c].replace("", "0").fillna(0))
    return df.assign(invoice_value=total.round(2))


def drop_placeholder_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove empty/template rows: every key field blank, '[ ]', '-', 'NA', or an Excel formula like '=G2+H2'."""
    key = [c for c in ("supplier_gstin", "invoice_no", "taxable_value") if c in df.columns]
    empty = pd.DataFrame({c: df[c].isna() | df[c].astype(str).str.match(PLACEHOLDER)
                          | df[c].astype(str).str.startswith("=") for c in key})
    return df[~empty.all(axis=1)]


def _clean_header(h: object) -> str:
    return "".join(ch for ch in str(h).lower() if ch.isalnum())


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {alias: std for std, aliases in COLUMN_ALIASES.items() for alias in [_clean_header(std), *aliases]}
    renames = {}
    for col in df.columns:
        std = lookup.get(_clean_header(col))
        if std and std not in renames.values():
            renames[col] = std
    return df.rename(columns=renames)


def to_number(s: pd.Series) -> pd.Series:
    """'1,18,000.00', '₹ 5,000', '(250.00)' -> floats."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.replace(r"[₹,\s]|Rs\.?", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    out = pd.to_numeric(t, errors="coerce")
    if out.isna().any():
        raise ValueError(f"non-numeric amount, e.g. {s[out.isna()].iloc[0]!r}")
    return out


def prepare(df: pd.DataFrame, id_col: str, prefix: str, label: str = "file") -> pd.DataFrame:
    df = standardise_columns(df)
    df = drop_placeholder_rows(df.dropna(how="all"))
    missing = [c for c in REQUIRED if c not in df.columns]
    if "invoice_value" in missing and "taxable_value" in df.columns:
        df = add_invoice_value_from_taxes(df)
        missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{label}: missing columns: {', '.join(missing)} "
                         f"(found: {', '.join(map(str, df.columns))})")
    if df.empty:
        raise ValueError(f"{label} has no invoices — it looks like an empty template. Fill in at least one row.")
    df = df.copy()
    df["taxable_value"] = to_number(df["taxable_value"])
    df["invoice_value"] = to_number(df["invoice_value"])
    if id_col not in df.columns:
        df.insert(0, id_col, [f"{prefix}{i:05d}" for i in range(len(df))])
    df["invoice_no"] = df["invoice_no"].astype(str)
    df["supplier_gstin"] = df["supplier_gstin"].astype(str).str.strip().str.upper()
    df["invoice_date"] = parse_dates(df["invoice_date"])
    return df


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO (2026-05-28) as exported by most systems, else Indian day-first (28-05-2026, 28/05/2026) as on the GST portal."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    s = s.astype(str).str.strip()
    iso_like = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso_like] = pd.to_datetime(s[iso_like], format="ISO8601", errors="coerce")
    out[~iso_like] = pd.to_datetime(s[~iso_like], dayfirst=True, format="mixed", errors="coerce")
    bad = out.isna()
    if bad.any():
        raise ValueError(f"unreadable invoice_date values, e.g. {s[bad].iloc[0]!r}")
    return out


def reconcile(books: pd.DataFrame, g2b: pd.DataFrame, model=None) -> dict[str, pd.DataFrame]:
    model = model or joblib.load(MODEL_PATH)
    books = prepare(books, "book_id", "B", "Purchase register")
    g2b = prepare(g2b, "g2b_id", "G", "GSTR-2B")
    return bucket(books, g2b, match(books, g2b, model))


def summary(buckets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in buckets.items():
        if name == "Missing in books":
            value = df.invoice_value.sum()
        elif "invoice_value_b" in df.columns:
            value = df.invoice_value_b.sum()
        else:
            value = df.invoice_value.sum()
        rows.append({"Status": name, "Invoices": len(df), "Value (₹)": round(value, 2), "Action": ACTIONS[name]})
    return pd.DataFrame(rows)


def to_excel(buckets: dict[str, pd.DataFrame]) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary(buckets).to_excel(xw, sheet_name="Summary", index=False)
        for name, df in buckets.items():
            out = df.copy()
            for c in out.columns:
                if pd.api.types.is_datetime64_any_dtype(out[c]):
                    out[c] = out[c].dt.date
            out.to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 70)
            ws.freeze_panes = "A2"
    return buf.getvalue()


def main() -> None:
    if len(sys.argv) == 4:
        books, g2b, out = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), Path(sys.argv[3])
    else:
        books = load_books(DATA_DIR / "test" / "purchase_register.csv")
        g2b = load_g2b(DATA_DIR / "test" / "gstr2b.csv")
        out = ROOT / "results" / "reconciliation_test.xlsx"
    buckets = reconcile(books, g2b)
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(to_excel(buckets))
    print(summary(buckets).to_string(index=False))
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()

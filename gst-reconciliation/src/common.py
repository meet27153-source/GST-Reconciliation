"""Shared helpers: loading data, normalising invoice numbers, and scoring any matcher against ground truth."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "matcher.joblib"

FY_SUFFIX = re.compile(r"[/\-]\d{2}[/\-]\d{2}$")   # "/26-27", "-26-27" at the end of an invoice no
LEADING_LETTERS = re.compile(r"^[A-Z]+")
NON_ALNUM = re.compile(r"[^A-Z0-9]")


GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def validate_gstin(g: object) -> bool:
    """True if the GSTIN has the right shape and its 15th character is the correct check digit."""
    g = str(g).strip().upper()
    if len(g) != 15 or any(c not in GSTIN_CHARS for c in g):
        return False
    total = 0
    for i, ch in enumerate(g[:14]):
        p = GSTIN_CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return g[14] == GSTIN_CHARS[(36 - total % 36) % 36]


def norm_invoice_no(raw: object) -> str:
    """
    Reduce an invoice number to a comparable key.

        INV/0123, INV-0123, inv0123, 123      -> 123
        045/26-27, 045-26-27, 45              -> 45
        RR-2026-00045, RR/2026/00045          -> 202600045

    Steps: uppercase/trim -> drop financial-year suffix -> keep letters+digits only
           -> drop the alphabetic prefix ("INV", "RR") -> drop leading zeros.
    """
    s = str(raw).upper().strip()
    s = FY_SUFFIX.sub("", s)
    s = NON_ALNUM.sub("", s)
    s = LEADING_LETTERS.sub("", s)
    return s.lstrip("0") or s or "0"


def load_books(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"invoice_no": str, "supplier_gstin": str})
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def load_g2b(path: Path) -> pd.DataFrame:
    return load_books(path)  # same column handling


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = DATA_DIR / name
    return load_books(d / "purchase_register.csv"), load_g2b(d / "gstr2b.csv"), pd.read_csv(d / "ground_truth.csv")


# ---------------------------------------------------------------- evaluation
def true_pairs(truth: pd.DataFrame) -> set[tuple[str, str]]:
    t = truth.dropna(subset=["book_id", "g2b_id"])
    return set(zip(t.book_id, t.g2b_id))


def score(pred: set[tuple[str, str]], truth: pd.DataFrame) -> dict:
    real = true_pairs(truth)
    tp = len(pred & real)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(real) if real else 0.0
    return {"pairs_predicted": len(pred), "correct": tp, "wrong": len(pred) - tp,
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def recall_by_scenario(pred: set[tuple[str, str]], truth: pd.DataFrame) -> pd.Series:
    t = truth.dropna(subset=["book_id", "g2b_id"]).copy()
    t["found"] = [(b, g) in pred for b, g in zip(t.book_id, t.g2b_id)]
    return t.groupby("scenario")["found"].mean()


def missing_detection(pred: set[tuple[str, str]], truth: pd.DataFrame, books: pd.DataFrame) -> dict:
    """
    How well do we flag invoices that are genuinely missing from GSTR-2B (ITC at risk)?
    Unmatched invoices with an invalid GSTIN go to their own "fix GSTIN" bucket, so they aren't flagged here.
    """
    matched_books = {b for b, _ in pred}
    valid = set(books.loc[books.supplier_gstin.map(validate_gstin), "book_id"])
    flagged = (set(books.book_id) - matched_books) & valid
    actually_missing = set(truth.loc[truth.scenario == "missing_in_2b", "book_id"])
    tp = len(flagged & actually_missing)
    return {"flagged_missing": len(flagged), "actually_missing": len(actually_missing),
            "precision": tp / len(flagged) if flagged else 0.0,
            "recall": tp / len(actually_missing) if actually_missing else 0.0}

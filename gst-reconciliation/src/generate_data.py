"""
Generate a synthetic purchase register (our books) and GSTR-2B (what suppliers filed),
with realistic mismatches and a ground-truth mapping between them.

Why synthetic: real GSTR-2B data is confidential. Because we inject the noise ourselves,
we know exactly which records truly match -> labels for training and honest evaluation.

Outputs (in data/<name>/):
  purchase_register.csv   our books
  gstr2b.csv              portal data
  ground_truth.csv        book_id <-> g2b_id, plus the noise type applied (for error analysis)

Run:  .venv\\Scripts\\python src\\generate_data.py              # data/train (seed 42) + data/test (seed 2027)
      .venv\\Scripts\\python src\\generate_data.py --seed 7 --name demo

Train and test use different seeds, so they have different vendors, GSTINs and invoices:
the model is evaluated on companies it has never seen.
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
N_INVOICES = 1500
PERIOD_START = date(2026, 4, 1)   # Q1 of FY 2026-27
PERIOD_DAYS = 91
OUR_STATE = "24"                  # Gujarat: intra-state -> CGST+SGST, else IGST

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
rng = random.Random(SEED)

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------- GSTIN helpers
def gstin_checksum(first14: str) -> str:
    """Official GSTIN check-digit algorithm (mod 36)."""
    total = 0
    for i, ch in enumerate(first14):
        product = GSTIN_CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += product // 36 + product % 36
    return GSTIN_CHARS[(36 - total % 36) % 36]


def make_gstin(state: str) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan = (
        "".join(rng.choice(letters) for _ in range(3))
        + "C"  # 4th PAN char 'C' = company
        + rng.choice(letters)
        + f"{rng.randint(0, 9999):04d}"
        + rng.choice(letters)
    )
    first14 = state + pan + "1Z"
    return first14 + gstin_checksum(first14)


# ---------------------------------------------------------------- vendors
# (book name we type in Tally, legal name the supplier registered with GST, state, style)
# style controls how that supplier formats invoice numbers.
VENDOR_SEED = [
    ("Shree Ambica Traders", "SHREE AMBICA TRADERS", "24", "slash"),
    ("Reliance Retail", "RELIANCE RETAIL LIMITED", "27", "dash"),
    ("Adani Logistics", "ADANI LOGISTICS LIMITED", "24", "fy"),
    ("Patel Hardware", "PATEL HARDWARE STORES", "24", "plain"),
    ("Infosys BPM", "INFOSYS BPM LIMITED", "29", "dash"),
    ("Arvind Mills", "ARVIND LIMITED", "24", "fy"),
    ("Office Mart", "OFFICEMART SOLUTIONS PRIVATE LIMITED", "24", "slash"),
    ("Jio Infocomm", "RELIANCE JIO INFOCOMM LIMITED", "27", "dash"),
    ("Mehta & Sons", "MEHTA AND SONS", "24", "plain"),
    ("Torrent Power", "TORRENT POWER LIMITED", "24", "fy"),
    ("Sai Stationery", "SAI STATIONERY MART", "24", "plain"),
    ("Tata Consultancy", "TATA CONSULTANCY SERVICES LIMITED", "27", "dash"),
    ("Gujarat Gas", "GUJARAT GAS LIMITED", "24", "fy"),
    ("Krishna Printers", "SHRI KRISHNA PRINTERS", "24", "slash"),
    ("Amazon Business", "AMAZON SELLER SERVICES PRIVATE LIMITED", "29", "dash"),
    ("Desai Transport", "DESAI ROADWAYS", "24", "plain"),
    ("Zydus Supplies", "ZYDUS HEALTHCARE SUPPLIES PVT LTD", "24", "fy"),
    ("Kothari Builders", "KOTHARI BUILDERS LLP", "24", "slash"),       # rent: recurring
    ("Nirma Chemicals", "NIRMA LIMITED", "24", "fy"),
    ("Wipro Infra", "WIPRO ENTERPRISES PRIVATE LIMITED", "29", "dash"),
    ("Shah Electricals", "SHAH ELECTRICALS", "24", "plain"),
    ("Bharat Petroleum", "BHARAT PETROLEUM CORPORATION LIMITED", "27", "fy"),
    ("Vadilal Foods", "VADILAL INDUSTRIES LIMITED", "24", "slash"),
    ("Joshi Consultants", "JOSHI & ASSOCIATES", "24", "plain"),         # retainer: recurring
    ("Cadila Packaging", "CADILA PACKAGING PVT. LTD.", "24", "fy"),
    ("Airtel", "BHARTI AIRTEL LIMITED", "27", "dash"),
    ("Parikh Furniture", "PARIKH FURNITURE HOUSE", "24", "slash"),
    ("Godrej Security", "GODREJ & BOYCE MFG. CO. LTD.", "27", "fy"),
    ("Rathod Courier", "RATHOD EXPRESS COURIER", "24", "plain"),
    ("Sun Pharma Supplies", "SUN PHARMACEUTICAL INDUSTRIES LTD", "24", "dash"),
]
RECURRING = {"Kothari Builders": 85_000.0, "Joshi Consultants": 25_000.0,
             "Jio Infocomm": 4_999.0, "Airtel": 2_999.0}

vendors: list[dict] = []


def init(seed: int) -> None:
    """Reset randomness and draw a fresh set of vendor GSTINs for this dataset."""
    global rng, vendors
    rng = random.Random(seed)
    vendors = [
        {"book_name": b, "legal_name": l, "state": s, "style": st, "gstin": make_gstin(s),
         # each supplier sells a typical order size -> consecutive invoices with similar amounts
         "base": round(rng.lognormvariate(9.5, 1.0), 2), "seq": rng.randint(1, 400)}
        for b, l, s, st in VENDOR_SEED
    ]


def branch_gstin(gstin: str) -> str:
    """Same PAN, registered in another state: how a supplier's other branch shows up."""
    state = rng.choice([s for s in ("24", "27", "29", "07", "33") if s != gstin[:2]])
    first14 = state + gstin[2:12] + "1Z"
    return first14 + gstin_checksum(first14)


def gstin_typo(gstin: str) -> str:
    """One wrong character typed in the books -> check digit no longer validates."""
    i = rng.randrange(2, 14)
    ch = rng.choice([c for c in GSTIN_CHARS if c != gstin[i]])
    return gstin[:i] + ch + gstin[i + 1:]


def format_invoice_no(style: str, seq: int, d: date) -> str:
    fy = f"{d.year % 100}-{(d.year + 1) % 100}" if d.month >= 4 else f"{(d.year - 1) % 100}-{d.year % 100}"
    return {
        "slash": f"INV/{seq:04d}",
        "dash": f"RR-{d.year}-{seq:05d}",
        "fy": f"{seq:03d}/{fy}",
        "plain": f"{seq}",
    }[style]


# ---------------------------------------------------------------- books
def build_books() -> pd.DataFrame:
    weights = [3 if v["state"] == OUR_STATE else 2 for v in vendors]
    rows = []

    # recurring monthly invoices: same vendor, same amount every month -> hard negatives
    for v in vendors:
        if v["book_name"] in RECURRING:
            for m in range(3):
                d = PERIOD_START.replace(month=PERIOD_START.month + m, day=rng.randint(1, 5))
                v["seq"] += 1
                rows.append(_invoice_row(v, v["seq"], d, RECURRING[v["book_name"]], 18))

    # regular purchases: invoice numbers are sequential per supplier, so dates and numbers move together
    for _ in range(N_INVOICES - len(rows)):
        v = rng.choices(vendors, weights=weights)[0]
        d = PERIOD_START + timedelta(days=rng.randrange(PERIOD_DAYS))
        if rng.random() < 0.5:
            taxable = round(v["base"] * rng.uniform(0.97, 1.03), 2)   # the usual order: near-twin amounts
        else:
            taxable = round(rng.lognormvariate(9.5, 1.1), 2)          # median ~₹13k, long tail
        if rng.random() < 0.15:
            taxable = float(round(taxable, -3))                       # round-number invoices
        rows.append(_invoice_row(v, 0, d, taxable, rng.choice([5, 12, 18, 18, 18, 28])))

    df = pd.DataFrame(rows).sort_values("invoice_date").reset_index(drop=True)
    # number invoices in date order per supplier (recurring ones keep their numbers)
    for v in vendors:
        idx = df.index[(df.supplier_gstin == v["gstin"]) & (df.invoice_no == "__")]
        for i in idx:
            v["seq"] += rng.choice([1, 1, 1, 2])
            df.at[i, "invoice_no"] = format_invoice_no(v["style"], v["seq"], df.at[i, "invoice_date"])
    df.insert(0, "book_id", [f"B{i:05d}" for i in range(len(df))])
    return df


def _invoice_row(v: dict, seq: int, d: date, taxable: float, rate: int) -> dict:
    tax = round(taxable * rate / 100, 2)
    intra = v["state"] == OUR_STATE
    return {
        "supplier_gstin": v["gstin"],
        "supplier_name": v["book_name"],
        "invoice_no": format_invoice_no(v["style"], seq, d) if seq else "__",  # "__" = numbered later
        "invoice_date": d,
        "taxable_value": taxable,
        "gst_rate": rate,
        "igst": 0.0 if intra else tax,
        "cgst": round(tax / 2, 2) if intra else 0.0,
        "sgst": round(tax / 2, 2) if intra else 0.0,
        "invoice_value": round(taxable + tax, 2),
        "legal_name_hidden": v["legal_name"],
    }


# ---------------------------------------------------------------- noise
def variant_invoice_no(no: str) -> str:
    """How the same invoice number often looks different on the portal."""
    options = [
        lambda s: s.replace("/", "-"),
        lambda s: s.replace("-", "/"),
        lambda s: s.replace("/", "").replace("-", ""),
        lambda s: s.lstrip("INV/").lstrip("0") or s,             # prefix + leading zeros dropped
        lambda s: s.split("/")[0].lstrip("0") if "/" in s else s,  # FY suffix dropped
        lambda s: s.lower(),
        lambda s: s + " ",
    ]
    out = rng.choice(options)(no)
    return out if out != no else no.replace("/", "-") + ("" if "/" in no else "A")


def typo(s: str) -> str:
    """One keying error. Retries so the result really differs (swapping '00' changes nothing)."""
    if len(s) < 3:
        return s + "1"
    for _ in range(20):
        i = rng.randrange(1, len(s) - 1)
        op = rng.choice(["swap", "drop", "dup", "sub"])
        if op == "swap":
            out = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        elif op == "drop":
            out = s[:i] + s[i + 1:]
        elif op == "dup":
            out = s[:i] + s[i] + s[i:]
        else:
            out = s[:i] + rng.choice("0123456789") + s[i + 1:]
        if out != s:
            return out
    return s + "1"


# probability of each scenario for a books invoice; remainder = clean match
SCENARIOS = [
    ("missing_in_2b", 0.07),     # supplier didn't file / filed late beyond period
    ("invno_format", 0.14),
    ("invno_typo", 0.04),
    ("amount_rounding", 0.08),   # off by up to ₹1
    ("amount_mismatch", 0.03),   # real difference: wrong value entered somewhere
    ("date_shift", 0.06),        # books dated on receipt, supplier on issue
    ("multi_noise", 0.05),       # format + rounding + date together
    ("invno_unrelated", 0.02),   # books hold our PO/GRN number, not the supplier's invoice no
    ("branch_gstin", 0.02),      # supplier filed from its other-state registration (same PAN)
    ("gstin_typo_books", 0.015), # wrong GSTIN keyed into the books
]


def pick_scenario() -> str:
    r, acc = rng.random(), 0.0
    for name, p in SCENARIOS:
        acc += p
        if r < acc:
            return name
    return "clean"


def build_gstr2b(books: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g_rows, truth = [], []
    books = books.copy()
    for b in books.itertuples(index=False):
        scenario = pick_scenario()
        if scenario == "missing_in_2b":
            truth.append({"book_id": b.book_id, "g2b_id": None, "scenario": scenario})
            continue

        inv_no, d, val, taxable = b.invoice_no, b.invoice_date, b.invoice_value, b.taxable_value
        gstin = b.supplier_gstin
        if scenario == "invno_unrelated":
            books.loc[books.book_id == b.book_id, "invoice_no"] = f"PO-{rng.randint(10000, 99999)}"
        if scenario == "branch_gstin":
            gstin = branch_gstin(gstin)
        if scenario == "gstin_typo_books":
            books.loc[books.book_id == b.book_id, "supplier_gstin"] = gstin_typo(gstin)
        if scenario in ("invno_format", "multi_noise"):
            inv_no = variant_invoice_no(inv_no)
        if scenario == "invno_typo":
            inv_no = typo(inv_no)
        if scenario in ("amount_rounding", "multi_noise"):
            delta = rng.choice([-1, -0.5, 0.5, 1, 0.01, -0.01])
            val, taxable = round(val + delta, 2), round(taxable + delta, 2)
        if scenario == "amount_mismatch":
            factor = rng.choice([0.9, 1.1, 0.5, 1.18])          # 1.18 = GST added twice
            val, taxable = round(val * factor, 2), round(taxable * factor, 2)
        if scenario in ("date_shift", "multi_noise"):
            d = d - timedelta(days=rng.randint(1, 6))

        g_id = f"G{len(g_rows):05d}"
        g_rows.append(_g_row(g_id, gstin, b.legal_name_hidden, inv_no, d, taxable, val, b.gst_rate))
        truth.append({"book_id": b.book_id, "g2b_id": g_id, "scenario": scenario})

    # invoices on the portal that were never booked (ITC you may be missing out on).
    # They use the supplier's next invoice numbers and usual amounts -> look like near-twins of booked ones.
    for _ in range(int(len(books) * 0.05)):
        v = rng.choice(vendors)
        d = PERIOD_START + timedelta(days=rng.randrange(PERIOD_DAYS))
        taxable = round(v["base"] * rng.uniform(0.97, 1.03) if rng.random() < 0.5
                        else rng.lognormvariate(9.5, 1.1), 2)
        rate = rng.choice([5, 12, 18, 18, 28])
        v["seq"] += 1
        g_id = f"G{len(g_rows):05d}"
        g_rows.append(_g_row(g_id, v["gstin"], v["legal_name"], format_invoice_no(v["style"], v["seq"], d),
                             d, taxable, round(taxable * (1 + rate / 100), 2), rate))
        truth.append({"book_id": None, "g2b_id": g_id, "scenario": "missing_in_books"})

    g2b = pd.DataFrame(g_rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return books, g2b, pd.DataFrame(truth)


def _g_row(g_id, gstin, legal_name, inv_no, d, taxable, val, rate) -> dict:
    tax = round(val - taxable, 2)
    intra = gstin[:2] == OUR_STATE
    return {
        "g2b_id": g_id,
        "supplier_gstin": gstin,
        "trade_legal_name": legal_name,
        "invoice_no": inv_no,
        "invoice_date": d,
        "taxable_value": taxable,
        "igst": 0.0 if intra else tax,
        "cgst": round(tax / 2, 2) if intra else 0.0,
        "sgst": round(tax / 2, 2) if intra else 0.0,
        "invoice_value": val,
    }


def generate(seed: int, name: str) -> None:
    init(seed)
    out = DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    books = build_books()
    books, g2b, truth = build_gstr2b(books)
    books.drop(columns="legal_name_hidden").to_csv(out / "purchase_register.csv", index=False)
    g2b.to_csv(out / "gstr2b.csv", index=False)
    truth.to_csv(out / "ground_truth.csv", index=False)

    print(f"[{name}] seed={seed}: {len(books)} book invoices, {len(g2b)} GSTR-2B records")
    print("  " + truth["scenario"].value_counts().to_string().replace("\n", "\n  "))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--name")
    args = ap.parse_args()
    if args.seed is not None:
        generate(args.seed, args.name or f"seed{args.seed}")
    else:
        generate(42, "train")
        generate(2027, "test")


if __name__ == "__main__":
    main()

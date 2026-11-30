"""
Build small, hand-crafted example files in the formats people actually export:

  purchase_register_example.csv   Tally-style purchase register (our books)
  gstr2b_example.csv              GST-portal-style GSTR-2B (B2B section)
  ANSWER_KEY.md                   what the right answer is for every tricky invoice

All suppliers are FICTIONAL and GSTINs are generated (valid check digit, not real registrations).
Our company is in Gujarat (state code 24), so Gujarat suppliers charge CGST+SGST and others IGST.

Run:  .venv\\Scripts\\python examples\\make_examples.py
"""
import csv
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_data import gstin_checksum  # noqa: E402

OUT = Path(__file__).resolve().parent
OUR_STATE = "24"


def gstin(state: str, pan: str) -> str:
    first14 = state + pan + "1Z"
    return first14 + gstin_checksum(first14)


# fictional suppliers: (book name, legal name on portal, state, PAN)
S = {
    "navrang":  ("Navrang Traders", "NAVRANG TRADERS", "24", "AAKFN4821C"),
    "sabar":    ("Sabar Packaging", "SABAR PACKAGING PRIVATE LIMITED", "24", "AAMCS7314K"),
    "meghdoot": ("Meghdoot Logistics", "MEGHDOOT LOGISTICS LLP", "27", "AAPFM2290Q"),
    "kesar":    ("Kesar Stationery", "KESAR STATIONERY MART", "24", "ABKPK5512M"),
    "trinetra": ("Trinetra Infotech", "TRINETRA INFOTECH PRIVATE LIMITED", "29", "AAHCT8843R"),
    "dhruv":    ("Dhruv Estates (Rent)", "DHRUV ESTATES", "24", "AAJFD1176P"),
    "sankalp":  ("Sankalp Electricals", "SANKALP ELECTRICALS", "24", "AQZPS4408H"),
    "vayu":     ("Vayu Cooling Systems", "VAYU COOLING SYSTEMS PRIVATE LIMITED", "27", "AADCV6632E"),
}
G = {k: gstin(v[2], v[3]) for k, v in S.items()}
VAYU_BRANCH = gstin("24", S["vayu"][3])   # Vayu's Gujarat branch: same PAN, different GSTIN

books, g2b, key = [], [], []


def tax_split(state: str, taxable: float, rate: int) -> tuple[float, float, float]:
    t = round(taxable * rate / 100, 2)
    return (0.0, round(t / 2, 2), round(t / 2, 2)) if state == OUR_STATE else (t, 0.0, 0.0)


def add(sup: str, inv: str, d: date, taxable: float, rate: int = 18, *, case: str, expect: str,
        g_inv: str | None = None, g_date: date | None = None, g_taxable: float | None = None,
        g_total: float | None = None, g_gstin: str | None = None, b_gstin: str | None = None,
        in_books: bool = True, in_2b: bool = True) -> None:
    book_name, legal, state, _ = S[sup]
    igst, cgst, sgst = tax_split(state, taxable, rate)
    total = round(taxable + igst + cgst + sgst, 2)
    if in_books:
        books.append({
            "Voucher Date": (d + timedelta(days=2)).strftime("%d-%m-%Y"),
            "Particulars": book_name,
            "GSTIN/UIN": b_gstin or G[sup],
            "Supplier Invoice No": inv,
            "Supplier Invoice Date": d.strftime("%d-%m-%Y"),
            "Taxable Value": f"{taxable:.2f}",
            "IGST": f"{igst:.2f}", "CGST": f"{cgst:.2f}", "SGST": f"{sgst:.2f}",
            "Invoice Value": f"{total:.2f}",
        })
    if in_2b:
        gt = g_taxable if g_taxable is not None else taxable
        gi, gc, gs = tax_split((g_gstin or G[sup])[:2], gt, rate)
        gtot = g_total if g_total is not None else round(gt + gi + gc + gs, 2)
        g2b.append({
            "GSTIN of supplier": g_gstin or G[sup],
            "Trade/Legal name": legal,
            "Invoice number": g_inv or inv,
            "Invoice type": "Regular",
            "Invoice Date": (g_date or d).strftime("%d-%m-%Y"),
            "Invoice Value(₹)": f"{gtot:,.2f}",
            "Place of supply": "Gujarat",
            "Supply Attract Reverse Charge": "No",
            "Rate(%)": rate,
            "Taxable Value (₹)": f"{gt:,.2f}",
            "Integrated Tax(₹)": f"{gi:.2f}", "Central Tax(₹)": f"{gc:.2f}", "State/UT Tax(₹)": f"{gs:.2f}",
            "Cess(₹)": "0.00",
            "ITC Availability": "Yes",
        })
    if case != "clean":
        key.append((book_name, inv if in_books else "—", g_inv or inv if in_2b else "—", case, expect))


D = date(2026, 4, 1)
# ---- ordinary invoices that match exactly
for i, (sup, inv, day, amt, rate) in enumerate([
    ("navrang", "NT/101", 3, 18450.00, 18), ("navrang", "NT/104", 19, 9320.50, 18),
    ("sabar", "SP-2026-0451", 5, 46200.00, 12), ("sabar", "SP-2026-0466", 27, 38900.00, 12),
    ("meghdoot", "MLL/26-27/0088", 8, 12500.00, 18), ("meghdoot", "MLL/26-27/0097", 22, 14250.00, 18),
    ("kesar", "1187", 10, 3480.00, 12), ("kesar", "1203", 24, 2915.75, 12),
    ("trinetra", "TI-INV-3301", 11, 75000.00, 18), ("sankalp", "SE/0778", 14, 21640.00, 18),
    ("sankalp", "SE/0791", 29, 8860.00, 18), ("vayu", "VCS/1402", 16, 132000.00, 28),
]):
    add(sup, inv, D + timedelta(days=day), amt, rate, case="clean", expect="Matched")

# ---- recurring rent: same amount every month, must pair month-to-month
for m, inv in [(0, "DE/R/04"), (30, "DE/R/05"), (61, "DE/R/06")]:
    add("dhruv", inv, D + timedelta(days=m), 85000.00, 18, case="clean", expect="Matched")

# ---- the tricky ones
add("navrang", "NT/107", D + timedelta(days=21), 15800.00,
    g_inv="NT-107", case="Invoice no formatted differently", expect="Matched")
add("kesar", "0045/26-27", D + timedelta(days=12), 6120.00, 12,
    g_inv="45", case="FY suffix + leading zeros dropped on portal", expect="Matched")
add("sankalp", "SE/0803", D + timedelta(days=33), 11250.00,
    g_total=13276.00, case="₹1 rounding difference", expect="Matched (rounding)")
add("sabar", "SP-2026-0479", D + timedelta(days=40), 52300.00, 12,
    g_date=D + timedelta(days=36), case="Booked on receipt, 4 days after invoice date", expect="Matched")
add("trinetra", "TI-INV-3342", D + timedelta(days=44), 42000.00,
    g_taxable=49560.00, case="Supplier charged GST on the GST-inclusive amount (×1.18)",
    expect="Matched - amount differs (GST may be counted twice)")
add("meghdoot", "MLL/26-27/0131", D + timedelta(days=47), 22000.00,
    g_taxable=24200.00, case="Amount differs by 10%", expect="Matched - amount differs")
add("navrang", "PO-55812", D + timedelta(days=50), 27640.00,
    g_inv="NT/112", case="Books hold our PO number, not supplier's invoice no", expect="Probable - review (numbers unrelated, so never auto-matched)")
add("vayu", "VCS/1466", D + timedelta(days=52), 98000.00, 28,
    g_gstin=VAYU_BRANCH, case="Supplier filed from its Gujarat branch GSTIN (same PAN)", expect="Matched (other GSTIN noted)")
add("sankalp", "SE/0812", D + timedelta(days=55), 7450.00,
    b_gstin=G["sankalp"][:7] + ("9" if G["sankalp"][7] != "9" else "8") + G["sankalp"][8:],
    case="GSTIN mistyped in our books", expect="Invalid GSTIN in books (+ its 2B record shows as Missing in books)")
add("kesar", "1250", D + timedelta(days=58), 4100.00, 12,
    in_2b=False, case="Supplier hasn't filed this invoice", expect="Missing in GSTR-2B")
add("sabar", "SP-2026-0492", D + timedelta(days=60), 46800.00, 12,
    in_2b=False, case="Supplier hasn't filed — and a near-twin invoice (0493) exists", expect="Missing in GSTR-2B")
add("sabar", "SP-2026-0493", D + timedelta(days=61), 46350.00, 12,
    case="Near-twin of the missing 0492 — must not be matched to it", expect="Matched (to 0493 only)")
add("meghdoot", "MLL/26-27/0140", D + timedelta(days=63), 9100.00,
    in_books=False, case="On portal, not in books", expect="Missing in books")
add("trinetra", "TI-INV-3371", D + timedelta(days=66), 18000.00,
    in_books=False, case="On portal, not in books", expect="Missing in books")
add("navrang", "NT/115", D + timedelta(days=68), 12880.00,
    g_inv="NT/151", case="Supplier typed digits swapped (115 → 151)", expect="Matched")

with open(OUT / "purchase_register_example.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(books[0]))
    w.writeheader()
    w.writerows(books)
with open(OUT / "gstr2b_example.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(g2b[0]))
    w.writeheader()
    w.writerows(g2b)

lines = ["# Answer key — example files", "",
         f"{len(books)} invoices in the purchase register, {len(g2b)} in GSTR-2B. "
         "Everything not listed below is an ordinary invoice that should simply be **Matched**.", "",
         "| Supplier | Books inv no | GSTR-2B inv no | Situation | Expected result |", "|---|---|---|---|---|"]
lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in key]
lines += ["", "Suppliers and GSTINs are fictional (generated with a valid check digit; not real registrations)."]
(OUT / "ANSWER_KEY.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {len(books)} book rows, {len(g2b)} GSTR-2B rows, {len(key)} answer-key cases to {OUT}")

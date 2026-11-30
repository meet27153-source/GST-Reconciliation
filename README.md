# GST Reconciliation Matcher

Match a company's **purchase register** (books) against **GSTR-2B** (what suppliers filed on the GST portal)
even when the same invoice looks different in each place. The output tells a CA what to do with every invoice:
claim ITC, check an amount, chase a supplier, fix a GSTIN, or book a missing purchase.

## The problem
Every month, CA firms reconcile books against GSTR-2B to decide how much Input Tax Credit (ITC) can be claimed.
A VLOOKUP fails because the same invoice rarely looks identical:

| In books | In GSTR-2B | Cause |
|---|---|---|
| `INV/0123` | `INV-0123`, `123`, `inv0123` | supplier/portal formatting |
| `045/26-27` | `0452627`, `45` | financial-year suffix |
| `PO-48213` | `RR-2026-00118` | books hold our PO number, not the supplier's invoice no |
| ₹11,800.00 | ₹11,801.00 | rounding |
| 05-May | 01-May | booked on receipt vs issue date |
| GSTIN `24ABC…` | GSTIN `27ABC…` (same PAN) | supplier filed from its other-state branch |
| ₹85,000 rent, every month | ₹85,000 rent, every month | identical recurring invoices — easy to mismatch |
| `INV/0123` ≈₹12,000 | `INV/0124` ≈₹12,000 | consecutive near-twin invoices — the classic false match |

## Approach
1. **Synthetic data with ground truth** (`generate_data.py`). Real GSTR-2B is confidential, so I generate it: 30 Indian
   suppliers with valid GSTINs (real check-digit algorithm), CGST/SGST vs IGST by state, sequential invoice numbers,
   typical order sizes, recurring invoices, and 11 injected mismatch types. Train (seed 42) and test (seed 2027) use
   **different suppliers and GSTINs**, so the model is evaluated on a company it has never seen.
2. **Baseline** (`baseline.py`): exact match on GSTIN + invoice no + value.
3. **Rules** (`rules.py`): normalise invoice numbers (`common.norm_invoice_no`), ₹1 tolerance.
4. **Blocking + features** (`matcher.py`): candidate pairs share a supplier **PAN** (so branch GSTINs are found) and are
   ≤60 days apart. 17 features: invoice-no similarity (normalised key, fuzzy ratios, digits), amount differences,
   a "GST counted twice" (×1.18) flag, date gaps, and how each pair ranks among that invoice's alternatives.
5. **Classifier + assignment**: gradient boosting gives P(same invoice); greedy one-to-one assignment takes the most
   confident pairs first so no record is used twice.
6. **Evaluation** (`train.py`): precision/recall on pairs, recall per mismatch type, error analysis.
7. **CA report** (`report.py`) and **web app** (`app.py`).

## Results (unseen test set)
| Approach | Precision | Recall | F1 | "Missing in 2B" precision |
|---|---|---|---|---|
| Exact match (VLOOKUP) | 100.0% | 56.5% | 0.722 | 16.8% |
| Rules: normalised inv no + ₹1 tolerance | 100.0% | 78.0% | 0.876 | 29.4% |
| Rules: normalised inv no, any amount | 99.9% | 81.6% | 0.899 | 33.5% |
| **Gradient boosting + assignment** | **100.0%** | **98.4%** | **0.992** | **100.0%** |

- A VLOOKUP leaves 44% of genuine matches unmatched — and **83% of what it calls "missing" isn't**. A CA chasing those
  suppliers wastes days. The model's "missing" list is exactly right.
- The 1.6% the model doesn't match are all invoices whose **GSTIN was mistyped in the books**. The GSTIN check digit
  catches every one, so they go to a separate "fix GSTIN" bucket instead of being guessed at.
- Full tables: `results/results.md`. Every error: `results/errors_test.csv`.

## Honest limitations — read before quoting the numbers
- **The data is synthetic.** The scores show the method works on the mismatch types I modelled; they are *not* a
  promise for real books. Real data will contain patterns I didn't simulate (credit notes, amendments in later months,
  one invoice split across lines, a supplier invoicing under a different PAN). The real test is a month of anonymised
  client data, labelled by a CA.
- **My first version of the data scored 100% on everything**, which was a sign the data was too easy, not that the
  model was perfect. I added near-twin invoices, PO numbers, branch GSTINs and GSTIN typos to make it realistic.
- **Feature importance is low and spread out** because features are redundant (if the invoice-number key is shuffled,
  the fuzzy ratio still carries the signal). Logistic regression scores the same as gradient boosting here — the simpler
  model is a valid choice and easier to explain.
- Credit/debit notes and GSTR-2B amendments aren't handled yet.

## Try it on the example files
`examples/` holds a small hand-crafted pair in real export formats — a Tally-style purchase register and a
GST-portal-style GSTR-2B (headers like `GSTIN of supplier`, `Invoice Value(₹)`, dd-mm-yyyy dates, `1,18,000.00`
amounts). Suppliers are fictional. `examples/ANSWER_KEY.md` lists the expected result for each of the 15 tricky
invoices; the matcher gets all 15 right. Common header names from the portal, Tally and ERPs are recognised
automatically.

Safeguard: a pair whose invoice numbers don't resemble each other is **never auto-matched**, however confident the
model is — it goes to *Probable - review*, because amount + date alone can coincide.

## Run it
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
cd src
..\.venv\Scripts\python generate_data.py     # data/train + data/test
..\.venv\Scripts\python train.py             # trains, evaluates, writes results/ and models/
..\.venv\Scripts\python report.py            # Excel report for data/test
..\.venv\Scripts\python report.py books.csv gstr2b.csv out.xlsx   # your own files
cd ..
.venv\Scripts\streamlit run src\app.py       # web app
.venv\Scripts\python -m pytest -q            # unit tests
```
Input CSVs need: `supplier_gstin, invoice_no, invoice_date, taxable_value, invoice_value`
(dates as `2026-05-28` or `28-05-2026`).

## Project layout
```
src/generate_data.py   synthetic books + GSTR-2B + ground truth
src/common.py          loading, invoice-no normalisation, GSTIN validation, metrics
src/baseline.py        exact match
src/rules.py           rule-based matcher
src/matcher.py         blocking, features, assignment, CA buckets
src/train.py           training + evaluation -> results/, models/
src/report.py          Excel report
src/app.py             Streamlit app
tests/test_core.py     unit tests
```

## Roadmap
- [x] Synthetic data with ground truth (train/test on different suppliers)
- [x] Baseline, rules, ML matcher, per-scenario evaluation, error analysis
- [x] CA report (Excel) + Streamlit app + unit tests
- [ ] Validate on real, anonymised client data labelled by a CA
- [ ] Credit/debit notes and amendments
- [ ] Probability calibration and a precision/recall curve for choosing the review threshold

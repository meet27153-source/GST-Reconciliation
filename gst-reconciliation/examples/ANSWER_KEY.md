# Answer key — example files

28 invoices in the purchase register, 28 in GSTR-2B. Everything not listed below is an ordinary invoice that should simply be **Matched**.

| Supplier | Books inv no | GSTR-2B inv no | Situation | Expected result |
|---|---|---|---|---|
| Navrang Traders | NT/107 | NT-107 | Invoice no formatted differently | Matched |
| Kesar Stationery | 0045/26-27 | 45 | FY suffix + leading zeros dropped on portal | Matched |
| Sankalp Electricals | SE/0803 | SE/0803 | ₹1 rounding difference | Matched (rounding) |
| Sabar Packaging | SP-2026-0479 | SP-2026-0479 | Booked on receipt, 4 days after invoice date | Matched |
| Trinetra Infotech | TI-INV-3342 | TI-INV-3342 | Supplier charged GST on the GST-inclusive amount (×1.18) | Matched - amount differs (GST may be counted twice) |
| Meghdoot Logistics | MLL/26-27/0131 | MLL/26-27/0131 | Amount differs by 10% | Matched - amount differs |
| Navrang Traders | PO-55812 | NT/112 | Books hold our PO number, not supplier's invoice no | Probable - review (numbers unrelated, so never auto-matched) |
| Vayu Cooling Systems | VCS/1466 | VCS/1466 | Supplier filed from its Gujarat branch GSTIN (same PAN) | Matched (other GSTIN noted) |
| Sankalp Electricals | SE/0812 | SE/0812 | GSTIN mistyped in our books | Invalid GSTIN in books (+ its 2B record shows as Missing in books) |
| Kesar Stationery | 1250 | — | Supplier hasn't filed this invoice | Missing in GSTR-2B |
| Sabar Packaging | SP-2026-0492 | — | Supplier hasn't filed — and a near-twin invoice (0493) exists | Missing in GSTR-2B |
| Sabar Packaging | SP-2026-0493 | SP-2026-0493 | Near-twin of the missing 0492 — must not be matched to it | Matched (to 0493 only) |
| Meghdoot Logistics | — | MLL/26-27/0140 | On portal, not in books | Missing in books |
| Trinetra Infotech | — | TI-INV-3371 | On portal, not in books | Missing in books |
| Navrang Traders | NT/115 | NT/151 | Supplier typed digits swapped (115 → 151) | Matched |

Suppliers and GSTINs are fictional (generated with a valid check digit; not real registrations).
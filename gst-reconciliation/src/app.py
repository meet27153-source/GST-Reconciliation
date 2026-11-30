"""
Step 8 — Streamlit app: upload books + GSTR-2B, see what to act on, download the Excel.

Run (from project root):  .venv\\Scripts\\streamlit run src\\app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib  # noqa: E402

import common  # noqa: E402
import matcher  # noqa: E402
import report  # noqa: E402

# Streamlit re-runs this script but keeps imported modules cached, so edits to report.py/matcher.py
# wouldn't show up until a restart. Reload them (in dependency order) on every run.
for _mod in (common, matcher, report):
    importlib.reload(_mod)
from common import DATA_DIR, MODEL_PATH  # noqa: E402
from report import ACTIONS, reconcile, summary, to_excel  # noqa: E402

st.set_page_config(page_title="GST Reconciliation", page_icon="🧾", layout="wide")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def run(books: pd.DataFrame, g2b: pd.DataFrame):
    buckets = reconcile(books, g2b, get_model())
    return buckets, to_excel(buckets)


st.title("🧾 GST Reconciliation — Purchase Register vs GSTR-2B")
st.caption("Matches invoices even when numbers are reformatted, amounts are off by rounding, dates differ, "
           "or the supplier filed from another branch. Nothing leaves your computer.")

with st.sidebar:
    st.header("Data")
    use_demo = st.toggle("Use demo data (synthetic)", value=True)
    books_file = st.file_uploader("Purchase register (CSV)", type="csv", disabled=use_demo)
    g2b_file = st.file_uploader("GSTR-2B (CSV)", type="csv", disabled=use_demo)
    st.markdown("**Needs:** supplier GSTIN, invoice no, invoice date, taxable value, and either an invoice "
                "total or the IGST/CGST/SGST columns. Common GST-portal, Tally and ERP headers are recognised.")

if use_demo:
    books = pd.read_csv(DATA_DIR / "test" / "purchase_register.csv")
    g2b = pd.read_csv(DATA_DIR / "test" / "gstr2b.csv")
elif books_file and g2b_file:
    books, g2b = pd.read_csv(books_file), pd.read_csv(g2b_file)
else:
    st.info("Upload both files in the sidebar, or switch on demo data.")
    st.stop()

try:
    buckets, xlsx = run(books, g2b)
except ValueError as e:
    st.error(f"Couldn't read the files: {e}")
    st.stop()

summ = summary(buckets)
cols = st.columns(len(summ))
for col, r in zip(cols, summ.itertuples(index=False)):
    col.metric(r.Status, f"{r.Invoices:,}", f"₹{r._2:,.0f}", delta_color="off")

st.download_button("⬇️ Download reconciliation (Excel)", xlsx, "gst_reconciliation.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

for name, df in buckets.items():
    with st.expander(f"{name} — {len(df):,} invoices", expanded=name in ("Matched - amount differs", "Missing in GSTR-2B")):
        st.caption(ACTIONS[name])
        st.dataframe(df, use_container_width=True, hide_index=True)

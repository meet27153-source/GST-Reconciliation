"""
Step 6 — train on data/train, evaluate every approach on data/test (unseen vendors/GSTINs).

Writes:
  models/matcher.joblib      the trained model used by report.py and app.py
  results/results.md         comparison table, per-scenario recall, feature importance
  results/errors_test.csv    every mistake on the test set, for error analysis

Run (from src/):  ..\\.venv\\Scripts\\python train.py
"""
from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import exact_match
from common import MODEL_PATH, ROOT, load, missing_detection, recall_by_scenario, score
from matcher import AUTO_MATCH, FEATURES, assign, candidates, features, label
from rules import rules_match

RESULTS = ROOT / "results"


def main() -> None:
    tr_books, tr_g2b, tr_truth = load("train")
    te_books, te_g2b, te_truth = load("test")

    tr = features(candidates(tr_books, tr_g2b))
    te = features(candidates(te_books, te_g2b))
    y_tr, y_te = label(tr, tr_truth), label(te, te_truth)

    # blocking recall: true pairs that even made it into the candidate set (upper bound for the model)
    real_te = te_truth.dropna(subset=["book_id", "g2b_id"])
    block_recall = y_te.sum() / len(real_te)
    print(f"Candidates: train {len(tr):,} pairs ({y_tr.sum()} true), test {len(te):,} pairs ({y_te.sum()} true)")
    print(f"Blocking keeps {block_recall:.1%} of true test pairs")

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
    }

    approaches: dict[str, set] = {
        "Exact match (VLOOKUP)": exact_match(te_books, te_g2b),
        "Rules: normalised inv no + ₹1 tolerance": rules_match(te_books, te_g2b),
        "Rules: normalised inv no, any amount": rules_match(te_books, te_g2b, tolerance=None),
    }
    assigned = {}
    for name, mdl in models.items():
        mdl.fit(tr[FEATURES], y_tr)
        a = assign(te, mdl.predict_proba(te[FEATURES])[:, 1])
        assigned[name] = a
        approaches[name] = set(zip(a.book_id, a.g2b_id))

    best_name = "Gradient boosting"
    best, best_assigned = models[best_name], assigned[best_name]
    auto = best_assigned[best_assigned.prob >= AUTO_MATCH]
    auto_score = score(set(zip(auto.book_id, auto.g2b_id)), te_truth)

    # ---------------------------------------------------------------- report
    rows, scen = [], {}
    for name, pred in approaches.items():
        s, md = score(pred, te_truth), missing_detection(pred, te_truth, te_books)
        rows.append({"Approach": name, "Precision": f"{s['precision']:.1%}", "Recall": f"{s['recall']:.1%}",
                     "F1": f"{s['f1']:.3f}", "Wrong matches": s["wrong"],
                     "'Missing in 2B' precision": f"{md['precision']:.1%}"})
        scen[name] = recall_by_scenario(pred, te_truth)
    table = pd.DataFrame(rows)
    scen_df = pd.DataFrame(scen).T.map("{:.0%}".format)

    imp = permutation_importance(best, te[FEATURES], y_te, scoring="average_precision",
                                 n_repeats=3, random_state=0, n_jobs=1)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)

    # error analysis
    pred_best = approaches[best_name]
    real = set(zip(real_te.book_id, real_te.g2b_id))
    scen_of = dict(zip(zip(real_te.book_id, real_te.g2b_id), real_te.scenario))
    errors = (
        [{"type": "wrong match", "book_id": b, "g2b_id": g, "scenario": ""} for b, g in pred_best - real]
        + [{"type": "missed match", "book_id": b, "g2b_id": g, "scenario": scen_of[(b, g)]} for b, g in real - pred_best]
    )
    err = pd.DataFrame(errors, columns=["type", "book_id", "g2b_id", "scenario"])
    detail = te.assign(prob=best.predict_proba(te[FEATURES])[:, 1])[
        ["book_id", "g2b_id", "invoice_no_b", "invoice_no_g", "invoice_value_b", "invoice_value_g", "date_diff", "prob"]]
    err = err.merge(detail, on=["book_id", "g2b_id"], how="left")

    RESULTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    err.to_csv(RESULTS / "errors_test.csv", index=False)

    md = [
        "# Results — evaluated on the unseen test set",
        f"\nTrain: {len(tr_books)} book / {len(tr_g2b)} GSTR-2B invoices (seed 42). "
        f"Test: {len(te_books)} / {len(te_g2b)} (seed 2027, different vendors and GSTINs).",
        f"\nBlocking (same supplier PAN, ≤60 days) keeps **{block_recall:.1%}** of true pairs; "
        "the rest have a mistyped GSTIN in the books and are routed to the 'Invalid GSTIN' bucket.\n",
        "## Pair matching\n", table.to_markdown(index=False),
        f"\nAuto-match bucket (P ≥ {AUTO_MATCH:.0%}): {auto_score['pairs_predicted']} pairs, "
        f"precision **{auto_score['precision']:.1%}** — this is what a CA would accept without review.\n",
        "## Recall by mismatch type\n", scen_df.to_markdown(),
        f"\n## What the model relies on ({best_name}, permutation importance)\n",
        importance.round(4).to_frame("importance").to_markdown(),
        f"\n## Errors\n\n{(err.type == 'wrong match').sum()} wrong matches, "
        f"{(err.type == 'missed match').sum()} missed matches. Missed by scenario:\n",
        err[err.type == "missed match"].scenario.value_counts().to_frame("count").to_markdown(),
    ]
    (RESULTS / "results.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + table.to_string(index=False))
    print(f"\nAuto-match bucket precision: {auto_score['precision']:.1%} ({auto_score['pairs_predicted']} pairs)")
    print("\nRecall by mismatch type:\n" + scen_df.to_string())
    print("\nTop features:\n" + importance.head(6).round(4).to_string())
    print(f"\nErrors: {len(err)} (see results/errors_test.csv). Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()

# Results — evaluated on the unseen test set

Train: 1500 book / 1463 GSTR-2B invoices (seed 42). Test: 1500 / 1459 (seed 2027, different vendors and GSTINs).

Blocking (same supplier PAN, ≤60 days) keeps **98.4%** of true pairs; the rest have a mistyped GSTIN in the books and are routed to the 'Invalid GSTIN' bucket.

## Pair matching

| Approach                                | Precision   | Recall   |    F1 |   Wrong matches | 'Missing in 2B' precision   |
|:----------------------------------------|:------------|:---------|------:|----------------:|:----------------------------|
| Exact match (VLOOKUP)                   | 100.0%      | 56.5%    | 0.722 |               0 | 16.8%                       |
| Rules: normalised inv no + ₹1 tolerance | 100.0%      | 78.0%    | 0.876 |               0 | 29.4%                       |
| Rules: normalised inv no, any amount    | 99.9%       | 81.6%    | 0.899 |               1 | 33.5%                       |
| Logistic regression                     | 100.0%      | 98.4%    | 0.992 |               0 | 100.0%                      |
| Gradient boosting                       | 100.0%      | 98.4%    | 0.992 |               0 | 100.0%                      |

Auto-match bucket (P ≥ 90%): 1362 pairs, precision **100.0%** — this is what a CA would accept without review.

## Recall by mismatch type

|                                         | amount_mismatch   | amount_rounding   | branch_gstin   | clean   | date_shift   | gstin_typo_books   | invno_format   | invno_typo   | invno_unrelated   | multi_noise   |
|:----------------------------------------|:------------------|:------------------|:---------------|:--------|:-------------|:-------------------|:---------------|:-------------|:------------------|:--------------|
| Exact match (VLOOKUP)                   | 0%                | 0%                | 0%             | 100%    | 100%         | 0%                 | 0%             | 0%           | 0%                | 0%            |
| Rules: normalised inv no + ₹1 tolerance | 0%                | 100%              | 0%             | 100%    | 100%         | 0%                 | 58%            | 27%          | 0%                | 59%           |
| Rules: normalised inv no, any amount    | 100%              | 100%              | 0%             | 100%    | 100%         | 0%                 | 58%            | 27%          | 0%                | 59%           |
| Logistic regression                     | 100%              | 100%              | 100%           | 100%    | 100%         | 15%                | 100%           | 100%         | 100%              | 100%          |
| Gradient boosting                       | 100%              | 100%              | 100%           | 100%    | 100%         | 15%                | 100%           | 100%         | 100%              | 100%          |

## What the model relies on (Gradient boosting, permutation importance)

|                    |   importance |
|:-------------------|-------------:|
| date_diff          |       0.0092 |
| key_equal          |       0.0004 |
| amt_within_1       |       0.0003 |
| date_diff_signed   |       0      |
| invno_partial      |       0      |
| amt_rank_g         |       0      |
| amt_abs_diff       |       0      |
| taxable_rel_diff   |       0      |
| invno_rank_b       |       0      |
| n_cand_b           |       0      |
| gst_double_counted |       0      |
| digits_equal       |       0      |
| same_gstin         |       0      |
| amt_rel_diff       |      -0      |
| invno_ratio        |      -0      |
| amt_rank_b         |      -0      |
| invno_rank_g       |      -0      |

## Errors

0 wrong matches, 22 missed matches. Missed by scenario:

| scenario         |   count |
|:-----------------|--------:|
| gstin_typo_books |      22 |
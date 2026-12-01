# Phase 4 · Source-data validation

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Audit the original CSV before any correction, fitting, or splitting. Notebook 02 and `src/validate_data.py` check the expected fields and binary labels, then count missing values, duplicate records and invalid ages.

## 2. Raw findings

| Check | Result | Downstream handling |
| --- | ---: | --- |
| Shape | 32,581 × 12 | Preserve the source intact |
| Duplicate rows | 165 | Drop exact duplicates |
| Age outside 18–100 | 5 | Remove invalid rows during cleaning |
| Missing employment length | 895 | Use the corresponding training median |
| Missing interest rate | 3,116 | Impute classification input using training median. Omit missing regression targets |
| Default / non-default rows | 7,108 / 25,473 | Use imbalance-aware classification evaluation |

## 3. Checks after raw validation

During splitting, enforce positive income/loan amount, valid grade and target labels. Cap work and credit-history length between zero and age minus 18, recompute the ratio, and deduplicate again. These row-level rules require no fitted statistics. Later checks independently reconstruct group assignments and fitted transforms. Dataset timestamps and real borrower identity are unavailable, so correlations and schema checks alone cannot establish leakage freedom.

## 4. Saved evidence

[raw_data_validation.json](raw_data_validation.json), [data_split_audit.json](data_split_audit.json), [validation source](../src/validate_data.py) and [leakage audit](LEAKAGE_AUDIT.md).

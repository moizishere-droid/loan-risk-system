# Phase 5 · Cleaning and shared profile split

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective

Prevent exact matching applicant profiles from crossing partitions and give both supervised models the same holdout boundary.

## 2. Procedure

1. Deduplicate 32,581 raw rows, removing 165. Filter five invalid rows.
2. Repair employment and credit-history chronology and recompute raw loan/income as amount divided by income. A second deduplication removes three additional rows, leaving 32,408.
3. Hash nine profile fields using pandas. Include age, income, home ownership, employment length, purpose, grade, amount, past-default flag and credit history. Exclude default outcome, interest rate and derived loan/income from the grouping key.
4. Stratify group IDs by their maximum default label. Use seed 42 to split 70%/30%, then split the 30% equally into validation and test.
5. Apply the group assignment to both tasks. Drop rows missing the regression target within each split and write each task's aligned X and y files. The regression inputs exclude both observed rate and default status.

## 3. Results and checks

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Classification | 22,682 | 4,861 | 4,865 |
| Regression | 20,534 | 4,379 | 4,401 |

There are 32,391 groups and zero cross-partition group overlap. Exact profile grouping is a proxy because the dataset has no borrower identifiers. The known-rate regression test rows are also classification holdouts, enabling assessment of the new-applicant chain.

## 4. Saved outputs

Notebook 03, [split code](../src/data_loader.py), [data_split_audit.json](data_split_audit.json), and `data/split_assignments.csv` with row ID, group and partition.

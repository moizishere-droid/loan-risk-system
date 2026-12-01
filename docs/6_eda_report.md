# Phase 6 · Exploratory data analysis

**Project** Loan Risk Assessment System · **Author** Abdul Moiz

## 1. Objective and inputs

Notebook 04 and `src/eda.py` use pandas and Matplotlib to describe the 22,682 classification training rows. Inputs and default labels come from `data/splits/X_train_cls.csv` and `y_train_cls.csv`. This keeps validation and test distributions out of exploratory decisions.

## 2. Findings

| Training characteristic | Observation |
| --- | --- |
| Default prevalence | 21.87%, motivating precision, recall and F1 alongside accuracy |
| Missingness | 623 employment values and 2,148 rates. Other fields in the training profile have no missing values |
| Age | Median 26 years |
| Annual income | Median 55,000, with a maximum above 2 million |
| Loan amount | Median 8,000 |
| Observed rate | Median 10.99% among rows with a rate |
| Most frequent categories | RENT (11,462), EDUCATION (4,482), grade A (7,536) |

## 3. Charts and interpretation

Plot 30-bin histograms for age, income, amount and known rates. Values above the 99th percentile are omitted from each display so the center of the distribution is legible. All rows stay available for modeling. The inspection describes data distribution and informs preprocessing discussions. Associations alone cannot establish causation or underwriting rules.

## 4. Saved outputs

[Detailed training profile](training_data_profile.json), [distribution figure](figures/training_overview.png), and [EDA source](../src/eda.py).

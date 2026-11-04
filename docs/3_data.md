# Data provenance

Source: [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset), original filename `credit_risk_dataset.csv`. The source CSV is unchanged: 32,581 rows, 12 columns. Its SHA-256 is `ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8`.

Cleaning removes 165 exact duplicates and five impossible-age rows, repairs employment/history chronology and recomputes loan-to-income ratios. Deduplicating again after deterministic repairs leaves 32,408 records. The cleaned CSV and profile-group split assignment are separate reproducibility artifacts, not competing dataset versions used for inference. Original source and derived data have different roles.

Both targets are preserved in the cleaned analysis CSV. They are excluded as required when creating task-specific inputs. Regression target values are never imputed. Grouping and all partition counts are recorded in `data_split_audit.json`. The selected upload manifest includes public raw/cleaned data, assignments and current splits. Runtime downloads only inference assets and SHAP backgrounds.

# Shared profile-group split

Seed 42; approximately 70% training, 15% validation, 15% test by group. Exact matching application-time profiles stay in one partition. Targets and interest rates do not define groups.

| Task | Training | Validation | Test |
|---|---:|---:|---:|
| Classification | 22,682 | 4,861 | 4,865 |
| Regression | 20,534 | 4,379 | 4,401 |

Regression uses the same assignment and drops missing interest-rate targets afterward. Its test rows are also held out from classification, enabling a 4,401-record chain evaluation. There are zero profile-group overlaps. The public data has no borrower ID, so exact-profile grouping is a conservative proxy rather than verified borrower-level isolation.

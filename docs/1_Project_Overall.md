# Project overview

The system is an educational portfolio demonstration of three tabular ML tasks, inference APIs, account-scoped persistence and a browser interface. It predicts default-risk scores, estimates interest rates for lender-assigned grades and groups borrower profiles. A threshold maps a default score to a demo approval/rejection recommendation. Both workflows also produce segmentation, including rejected cases.

The current supervised estimators and GMM were retrained after shared profile-group splitting. See `verification_results.json` for the current figures and `LEAKAGE_AUDIT.md` for controls and limits. This project does not establish a production lending policy, monitoring service or financial benefit to a bank.

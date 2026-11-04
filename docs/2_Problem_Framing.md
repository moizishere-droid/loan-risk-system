# Problem framing

Classification asks whether a borrower is likely to default given their profile and assigned interest rate. Regression estimates an interest rate given a profile with a lender-assigned grade. Segmentation summarizes application profiles without an outcome target.

The new-applicant workflow predicts an interest rate and passes it into classification. The existing-loan workflow uses the supplied rate. Approval/rejection is an illustrative rule at score 0.6, not an observed dataset label: the actual supervised label is default/non-default.

We compare classification F1 and ROC-AUC with precision/recall, regression R² with RMSE/MAE in percentage points, and clustering silhouette with additional separation measures and minimum cluster-size eligibility. No metric alone establishes real-world suitability. See the leakage audit for the application-time grade assumption and data limitations.

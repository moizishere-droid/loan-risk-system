# Current explainability

Notebook 10 and `src/explainability.py` compute reproducible SHAP summaries using 32 training examples and a 50-row training background. See `explainability_results.json` for rankings and sample sizes. These are small descriptive summaries, not a population-wide causal study. Runtime explainers use a deterministic 100-row training background.

The API separates strictly positive and negative contributions. Plain-language explanations state which model factors raise/lower a score; they do not infer that an absent one-hot category describes the applicant, call a value high merely from a feature name, or claim causal effects. Float32 inference inputs match the deployed model contract. Regression SHAP is in percentage-point contributions; classification explanations describe raw model score contributions.

Loan grade is a strong interest-rate signal. This is plausible only if it is already lender-assigned at prediction time; provenance is not independently certified. Tail residuals and individual errors remain visible in `figures/evaluation.png`.

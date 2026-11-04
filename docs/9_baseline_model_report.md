# Current baseline comparison

Notebook 07 and `src/baselines.py` fit Dummy, linear/logistic and simple decision-tree baselines on the current training partition and compare validation only. Results overwrite `models/Baseline_Results/baseline_results.json`.

Validation classification F1: Dummy 0.0000; Logistic Regression 0.6394; Decision Tree 0.7732. Validation regression R²: Dummy −0.0004; Linear Regression 0.8762; Decision Tree 0.8843. The selected final candidates score validation F1 0.8377 and R² 0.9079. These comparisons use the same partition and are more useful than comparing older results from different splits.

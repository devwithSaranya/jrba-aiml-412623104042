
# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold() | Probability equal to the threshold is incorrectly classified as 0. | Used `>` instead of `>=`. | Changed `>` to `>=`. | Pytest boundary tests. |
| 2 | encode_labels() | Mixed-case and space-padded labels cause a KeyError. | Direct dictionary lookup without normalizing input. | Used `v.strip().lower()` before dictionary lookup. | Pytest tests for mixed-case labels and spaces. |
| 3 | split_and_scale() | Test data influences the scaling statistics. | Scaler was fitted on the complete dataset before splitting. | Split data first, fit scaler only on training data, and transform test data. | Code review and regression test. |
| 4 | confusion_counts() | False positives and false negatives are counted incorrectly. | FP and FN conditions were swapped. | Corrected the conditions for FP and FN. | Code review and pytest tests. |
| 5 | precision_recall() | Division by zero causes an error when there are no positive predictions or actual positives. | No zero-denominator handling. | Return 0.0 when the denominator is zero. | Regression tests. |
| 6 | f1() | F1 score is calculated incorrectly. | Used arithmetic mean instead of harmonic mean. | Applied the correct harmonic mean formula. | Regression tests. |

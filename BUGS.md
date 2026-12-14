# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold() | Probability equal to the threshold is incorrectly classified as 0. | Used `>` instead of `>=`. | Changed `>` to `>=` so equal values are also classified as churn. | Pytest boundary tests failed and showed the expected result. |
| 2 | encode_labels() | Mixed-case and space-padded labels cause a KeyError. | Direct dictionary lookup without normalizing input. | Used `v.strip().lower()` before dictionary lookup. | Pytest tests for mixed-case labels and spaces. |

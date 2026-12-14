# Model Card - MFN Churn Model

## 1. What the model does

The model predicts whether an MFN customer is likely to leave the service (churn). It helps the team identify customers who may need attention and take suitable customer-retention actions. The prediction is a warning signal, not a final decision.

## 2. Data

The dataset is loaded from `data/customers.csv`.

The original dataset is cleaned by removing rows with unknown churn outcomes, duplicate customer IDs, and invalid tenure values. After cleaning, the dataset contains 600 customer records.

The model uses the following features:

- Numeric: `tenure_months`, `monthly_fee`, `avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`.
- Categorical: `plan`, `payment_mode`.

The target column is `churned`.

The `customer_id` column is excluded because it is only an identifier. `area_type` is used for the fairness check, not for prediction. `final_bill_raised` is excluded because it is only known when a customer is already leaving, which would cause data leakage.

Missing internet speed values are handled using median imputation inside the training pipeline. Categorical features are converted using one-hot encoding, and numeric features are scaled.

## 3. Results

Test set: 150 rows, including 40 churners.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage run (not usable) | 0.993 | 1.000 | 0.975 | 0.987 |

I would choose `logistic_balanced` for an initial trial because it has the highest recall (0.600) among the usable models. It identifies more actual churners, although its accuracy and precision are lower. The team should review its predictions before taking action. The leakage model is excluded because it uses information that would not be available at prediction time.

## 4. Fairness check

The model's recall is higher for urban customers (0.682) than rural customers (0.500), a difference of 0.182. This means it misses more actual churners in the rural group.

The gap may be related to differences in the data, sample size, or customer behaviour. MFN should monitor performance for both groups, collect representative data, and review predictions before contacting customers.

## 5. Limitations and safe use

The model may make incorrect predictions because it learns from historical data and customer behaviour can change. Its performance may also differ between customer groups.

The model should support the team's decisions, not replace human judgement. It must not be used alone to disconnect customers, deny service, or penalise anyone. Predictions should be reviewed by the team before taking customer-retention actions.

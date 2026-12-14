"""Task 2 - train, compare and check the churn models."""
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m",
           "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


# AI-assisted (Claude), not yet checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """All preprocessing is inside the pipeline, so fit() sees training rows only."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    columns = ColumnTransformer([
        ("num", numbers, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", columns), ("model", model)])


# AI-assisted (Claude), not yet checked by me
def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), not yet checked by me
def group_report(y_true, y_pred, groups):
    """One row per group: size, actual and predicted churn %, recall."""
    data = pd.DataFrame({"actual": list(y_true), "pred": list(y_pred),
                         "group": list(groups)})
    rows = {}
    for name, part in data.groupby("group", sort=True):
        churners = part[part["actual"] == 1]
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["actual"].mean()) * 100, 1),
            "predicted_churn_pct": round(float(part["pred"].mean()) * 100, 1),
            "recall": round(float(churners["pred"].mean()), 3) if len(churners) else 0.0,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# AI-assisted (Claude), not yet checked by me
def main(argv=None):
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  "
          f"Test churners: {int(y_test.sum())}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        fitted[name] = build_pipeline(model).fit(X_train, y_train)
        results[name] = evaluate(fitted[name], X_test, y_test)
        print(name, results[name])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_pipeline(models["logistic_balanced"]),
                             X_train, y_train, cv=cv, scoring="f1")
    print(f"CV F1 logistic_balanced: {scores.mean():.3f} \u00b1 {scores.std():.3f}")

    # Leakage experiment: final_bill_raised is only known once a customer is leaving
    leak_cat = CATEGORICAL + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, NUMERIC + leak_cat)
    leak = build_pipeline(LogisticRegression(max_iter=1000), categorical=leak_cat)
    results["leakage"] = evaluate(leak.fit(Xl_train, yl_train), Xl_test, yl_test)
    print("leakage", results["leakage"])

    print("\nGroup report (logistic_balanced, test rows)")
    pred = fitted["logistic_balanced"].predict(X_test)
    print(group_report(y_test, pred, df.loc[X_test.index, "area_type"]).to_string())

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

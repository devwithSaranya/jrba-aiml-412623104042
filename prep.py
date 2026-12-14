"""Task 1 - load, clean and explore MFN's customer data."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COUNT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted, checked by me
def clean_customers(raw):
    """Apply rules R1-R8 and return a new DataFrame."""
    # R1: strip spaces (apply returns a new frame, so raw is unchanged)
    df = raw.apply(lambda col: col.str.strip())
    # R2: Title case
    for col in ["plan", "area_type"]:
        df[col] = df[col].str.title()
    # R3: "Rs 1,099" -> 1099
    df["monthly_fee"] = (df["monthly_fee"].str.replace("Rs", "", regex=False)
                         .str.replace(",", "", regex=False).str.strip().astype(int))
    # R4: yes/no -> 1/0, drop unknown outcomes
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"])
    # R5: keep the first row of each customer
    df = df.drop_duplicates(subset="customer_id", keep="first")
    # R6: tenure must be a whole number of at least 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[(tenure >= 1) & (tenure % 1 == 0)].copy()
    df["tenure_months"] = df["tenure_months"].astype(float).astype(int)
    df["churned"] = df["churned"].astype(int)
    # R7: missing speed stays NaN (filled later, from training rows only)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    # R8: counts to int, reset the index
    for col in COUNT_COLUMNS:
        df[col] = df[col].astype(int)
    return df[list(raw.columns)].reset_index(drop=True)


def churn_rate_by(df, column):
    """Churn rate in % for each value of the column, sorted."""
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


# AI-assisted, checked by me
def save_chart(df, path):
    """Two bar charts side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        churn_rate_by(df, column).plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Churn % by {column}")
        ax.set_ylabel("Churn %")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    save_chart(clean, "out/eda.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Malligai Fibernet - Churn Model and Ticket Classifier

## How to run
    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

Run all commands from this folder. Tests: `python -m pytest`

| Command | What it does |
|---|---|
| `python prep.py` | Cleans the customer data, writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Trains and compares the churn models, writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Sorts one support ticket, or sends it to a person |

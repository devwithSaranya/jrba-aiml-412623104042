import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

# AI-assisted, checked by me
def test_clean_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        prep.load_raw(tmp_path / "missing.csv")


def test_features_have_no_leakage_or_ids():
    banned = {"customer_id", "area", "area_type", "final_bill_raised", "churned"}
    assert not banned & set(train.FEATURES)


def test_group_report():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], list("BAABB"))
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_short_ticket_needs_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    assert tickets.predict_ticket(model, "hello") == ("needs_human", 0.36)


def test_tickets_without_text_prints_usage(capsys):
    assert tickets.main([]) == 1
    assert "Usage:" in capsys.readouterr().err

def test_threshold_boundary_custom():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_invalid_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_valid_ticket_prediction():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])

    category, confidence = tickets.predict_ticket(
        model, "My internet connection is not working"
    )

    assert category in tickets.CATEGORIES
    assert 0.0 <= confidence <= 1.0


# ---- ml_utils regression tests ----

def test_confusion_counts():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]

    assert ml_utils.confusion_counts(y_true, y_pred) == (1, 1, 1, 1)


def test_precision_recall():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]

    assert ml_utils.precision_recall(y_true, y_pred) == (0.5, 0.5)


def test_precision_recall_zero_division():
    y_true = [0, 0]
    y_pred = [0, 0]

    assert ml_utils.precision_recall(y_true, y_pred) == (0.0, 0.0)


def test_f1_score():
    assert ml_utils.f1(0.8, 0.5) == 0.615


def test_f1_zero():
    assert ml_utils.f1(0.0, 0.0) == 0.0


def test_split_and_scale_no_data_leakage():
    import numpy as np
    from sklearn.model_selection import train_test_split

    X = np.array([[i] for i in range(8)])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    _, _, _, _, scaler = ml_utils.split_and_scale(X, y)

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    assert scaler.mean_[0] == pytest.approx(X_train.mean())

def test_confusion_counts_different_lengths():
    with pytest.raises(ValueError):
        ml_utils.confusion_counts([0, 1], [0])

"""Task 3 - sort support tickets; unsure ones go to a person."""
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]
USAGE = 'Usage: python tickets.py "<ticket text>"'


def clean_text(text):
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r" +", " ", text).strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


# AI-assisted, checked by me
def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted, checked by me
def top_words(model, category, n=5):
    nb = model.named_steps["nb"]
    words = model.named_steps["tfidf"].get_feature_names_out()
    scores = nb.feature_log_prob_[list(nb.classes_).index(category)]
    ranked = sorted(zip(words, scores), key=lambda pair: (-pair[1], pair[0]))
    return [str(word) for word, _ in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    probability = float(probabilities[best])
    category = str(model.classes_[best])
    if probability < min_confidence:
        category = "needs_human"
    return category, round(probability, 2)


# AI-assisted, checked by me
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    text = " ".join(argv).strip()
    if not text:
        print(USAGE, file=sys.stderr)
        return 1
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, text)
    note = " - send to a support agent" if category == "needs_human" else ""
    print(f"{category} ({probability:.2f}){note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

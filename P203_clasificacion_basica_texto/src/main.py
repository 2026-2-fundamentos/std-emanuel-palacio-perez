import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "sentences.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"


def main():
    data = pd.read_csv(DATA_FILE).dropna(subset=["phrase", "target"])
    x_train, x_test, y_train, y_test = train_test_split(
        data["phrase"],
        data["target"],
        test_size=0.25,
        random_state=42,
        stratify=data["target"],
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
    )
    x_train_vectorized = vectorizer.fit_transform(x_train)
    x_test_vectorized = vectorizer.transform(x_test)
    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    classifier.fit(x_train_vectorized, y_train)
    predictions = classifier.predict(x_test_vectorized)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, SUBMISSION_DIR / "clf.pkl")
    joblib.dump(vectorizer, SUBMISSION_DIR / "vectorizer.pkl")
    (SUBMISSION_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

import json
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ACTIVITY_DIR / "submission"


def main():
    dataset = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.25,
        random_state=42,
        stratify=dataset.target,
    )
    estimator = make_pipeline(
        StandardScaler(),
        SVC(C=5, gamma="scale", kernel="rbf"),
    )
    estimator.fit(x_train, y_train)
    predictions = estimator.predict(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(y_test, predictions, average="macro"),
        "recall_macro": recall_score(y_test, predictions, average="macro"),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "classes": [int(value) for value in estimator.classes_],
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, SUBMISSION_DIR / "estimator.pkl")
    (SUBMISSION_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

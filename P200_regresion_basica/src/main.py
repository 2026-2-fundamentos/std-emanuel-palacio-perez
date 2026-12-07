from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "auto_mpg.csv"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"
TARGET = "MPG"


def main():
    data = pd.read_csv(DATA_FILE, na_values="?").dropna(subset=[TARGET])
    features = data.drop(columns=[TARGET])
    target = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    basic_preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    flexible_preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
        ]
    )

    x_train_basic = basic_preprocessor.fit_transform(x_train)
    x_test_basic = basic_preprocessor.transform(x_test)
    x_train_flexible = flexible_preprocessor.fit_transform(x_train)
    x_test_flexible = flexible_preprocessor.transform(x_test)

    models = {
        "linear_regression": LinearRegression().fit(x_train_basic, y_train),
        "flexible_linear_regression": LinearRegression().fit(
            x_train_flexible, y_train
        ),
        "mlp_regressor": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            alpha=0.01,
            max_iter=1000,
            early_stopping=True,
            random_state=42,
        ).fit(x_train_basic, y_train),
    }

    rows = []
    for name, model in models.items():
        transformed_test = (
            x_test_flexible
            if name == "flexible_linear_regression"
            else x_test_basic
        )
        predictions = model.predict(transformed_test)
        rows.append(
            {
                "model": name,
                "mae": mean_absolute_error(y_test, predictions),
                "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
                "r2": r2_score(y_test, predictions),
            }
        )

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(basic_preprocessor, SUBMISSION_DIR / "features_preprocessor.pkl")
    joblib.dump(
        flexible_preprocessor,
        SUBMISSION_DIR / "flexible_features_preprocessor.pkl",
    )
    joblib.dump(
        models["flexible_linear_regression"],
        SUBMISSION_DIR / "linear_flexible_model.pkl",
    )
    joblib.dump(models["mlp_regressor"], SUBMISSION_DIR / "mlp.pkl")
    pd.DataFrame(rows).to_csv(SUBMISSION_DIR / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()

"""Train and evaluate a leakage-safe regression pipeline."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from . import data_analysis
except ImportError:
    import data_analysis

logger = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent

# Columns that encode the same physical quantity in alternate units must never
# be used to predict one another.
LEAKAGE_GROUPS = [
    {"distance_km", "distance_ly", "distance_light_years", "distance_parsecs", "distance_lunar"},
]


def select_features(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist")
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        raise ValueError("The target must be numeric")
    blocked = {target_column, "name", "approach_date"}
    for group in LEAKAGE_GROUPS:
        if target_column in group:
            blocked.update(group)
    features = df.drop(columns=[column for column in blocked if column in df.columns])
    features = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    combined = pd.concat([features, df[target_column].rename(target_column)], axis=1).dropna()
    features = combined.drop(columns=[target_column])
    target = combined[target_column]
    if features.empty or len(features) < 3:
        raise ValueError("At least three complete rows and one independent numeric feature are required")
    if features.shape[1] == 0:
        raise ValueError("No independent numeric features remain after leakage checks")
    return features, target


def train_model(df: pd.DataFrame, target_column: str, *, save_path: Path | str | None = None):
    X, y = select_features(df, target_column)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline = Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])
    folds = min(5, len(X_train))
    if folds < 2:
        raise ValueError("Not enough training rows for cross-validation")
    cv = KFold(n_splits=folds, shuffle=True, random_state=42)
    cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "cv_r2_mean": float(np.mean(cv_r2)),
        "cv_r2_std": float(np.std(cv_r2)),
        "test_r2": float(r2_score(y_test, predictions)) if len(y_test) > 1 else float("nan"),
        "test_rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "features": list(X.columns),
        "target": target_column,
    }
    if save_path is not None:
        joblib.dump(pipeline, save_path)
    logger.info("Cross-validated R²: %.4f ± %.4f; test R²: %.4f; test RMSE: %.4f", metrics["cv_r2_mean"], metrics["cv_r2_std"], metrics["test_r2"], metrics["test_rmse"])
    return pipeline, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-type", choices=["asteroids", "exoplanets"], required=True)
    parser.add_argument("--target", help="Numeric target column; defaults to distance_lunar or distance_light_years")
    parser.add_argument("--save", nargs="?", const="model_pipeline.pkl", default=None, help="Save pipeline to this path (default: model_pipeline.pkl)")
    parser.add_argument("--no-show", action="store_true", help="Accepted for command-line consistency; training has no GUI")
    args = parser.parse_args()
    df = data_analysis.load_data(args.data_type)
    target = args.target or ("distance_lunar" if args.data_type == "asteroids" else "distance_light_years")
    _, metrics = train_model(df, target, save_path=args.save)
    print(f"Model pipeline fitted. Features: {', '.join(metrics['features'])}")
    print(f"Cross-validated R²: {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")
    print(f"Test R²: {metrics['test_r2']:.4f}; test RMSE: {metrics['test_rmse']:.4f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

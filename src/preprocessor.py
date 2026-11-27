"""
Feature Engineering and Preprocessing Pipeline for Flight Delay Prediction.

Handles:
- Leakage-free feature selection (excludes simulated_delay_minutes and IDs)
- One-hot encoding of categorical operational features
- Standard scaling of continuous numerical features
- Stratified 80:20 train-test splitting
- Preprocessor serialization for real-time inference in Streamlit
"""
import joblib
import pandas as pd
import numpy as np
from typing import Tuple, List
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from src.config import (
    PROCESSED_DATA_DIR,
    TEST_SIZE,
    RANDOM_SEED,
)

# Feature definitions
CATEGORICAL_FEATURES: List[str] = [
    "airline",
    "origin_airport",
    "destination_airport",
    "weather_condition",
    "congestion_level",
]

NUMERICAL_FEATURES: List[str] = [
    "departure_hour",
    "month",
    "day_of_week",
    "is_weekend",
    "turnaround_time_mins",
    "distance_km",
    "scheduled_flight_duration_mins",
]

TARGET_COLUMN: str = "is_delayed"
LEAKAGE_COLUMNS: List[str] = ["flight_id", "simulated_delay_minutes", "region"]


def create_preprocessor() -> ColumnTransformer:
    """
    Construct scikit-learn ColumnTransformer for numerical scaling and categorical encoding.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def prepare_datasets(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    save_artifacts: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, ColumnTransformer]:
    """
    Preprocess raw dataset, perform stratified train-test split, fit preprocessor on train only,
    and optionally save processed sets and preprocessor pipeline.

    Returns
    -------
    X_train_df, X_test_df, y_train, y_test, fitted_preprocessor
    """
    # 1. Ensure leakage columns are safely removed from feature matrix
    cols_to_drop = [c for c in LEAKAGE_COLUMNS if c in df.columns] + [TARGET_COLUMN]
    X_raw = df.drop(columns=cols_to_drop, errors="ignore")
    y = df[TARGET_COLUMN].values

    # 2. Stratified train-test split (80:20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 3. Fit preprocessor strictly on training data
    preprocessor = create_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    X_test_transformed = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out()

    # Wrap transformed arrays as DataFrames for readability and feature inspection
    X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names, index=X_train_raw.index)
    X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names, index=X_test_raw.index)

    if save_artifacts:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        # Save preprocessor
        joblib.dump(preprocessor, PROCESSED_DATA_DIR / "preprocessor.joblib")
        # Save processed train/test sets with target
        train_export = X_train_df.copy()
        train_export[TARGET_COLUMN] = y_train
        train_export.to_csv(PROCESSED_DATA_DIR / "train_data.csv", index=False)

        test_export = X_test_df.copy()
        test_export[TARGET_COLUMN] = y_test
        test_export.to_csv(PROCESSED_DATA_DIR / "test_data.csv", index=False)
        print(f"[Preprocessor] Preprocessing complete. Feature dimensionality: {len(feature_names)}")
        print(f"[Preprocessor] Train records: {len(X_train_df)}, Test records: {len(X_test_df)}")

    return X_train_df, X_test_df, y_train, y_test, preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Helper to retrieve clean feature names from fitted ColumnTransformer."""
    return list(preprocessor.get_feature_names_out())

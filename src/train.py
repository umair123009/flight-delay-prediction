"""
Model Training Module for Flight Delay Prediction.

Trains and serializes 4 competitive machine learning models:
1. Logistic Regression (Linear Baseline Classifier)
2. Random Forest Classifier (Bagging Non-Linear Ensemble)
3. XGBoost Classifier (Extreme Gradient Boosting Ensemble)
4. LightGBM Classifier (Light Gradient Boosting Machine)
"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
)


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = RANDOM_SEED,
) -> LogisticRegression:
    """Train a regularized Logistic Regression baseline classifier."""
    print("[Training] Fitting Logistic Regression baseline...")
    lr = LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
        class_weight="balanced",
    )
    lr.fit(X_train, y_train)
    return lr


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 250,
    max_depth: int = 14,
    min_samples_split: int = 6,
    min_samples_leaf: int = 2,
    random_state: int = RANDOM_SEED,
) -> RandomForestClassifier:
    """Train a Random Forest classifier capable of learning non-linear interactions."""
    print("[Training] Fitting Random Forest ensemble...")
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 250,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    random_state: int = RANDOM_SEED,
) -> XGBClassifier:
    """Train an XGBoost gradient boosted classifier."""
    print("[Training] Fitting XGBoost Classifier...")
    # Calculate scale_pos_weight for balanced handling of delay events
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos = neg_count / max(1, pos_count)

    xgb = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos,
        random_state=random_state,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    return xgb


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 250,
    max_depth: int = 6,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    random_state: int = RANDOM_SEED,
) -> LGBMClassifier:
    """Train a LightGBM classifier with leaf-wise tree growth."""
    print("[Training] Fitting LightGBM Classifier...")
    lgbm = LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        class_weight="balanced",
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )
    lgbm.fit(X_train, y_train)
    return lgbm


def train_all_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    save_models: bool = True,
) -> Dict[str, Any]:
    """Train all 4 models and save artifacts."""
    models = {}
    models["logistic_regression"] = train_logistic_regression(X_train, y_train)
    models["random_forest"] = train_random_forest(X_train, y_train)
    models["xgboost"] = train_xgboost(X_train, y_train)
    models["lightgbm"] = train_lightgbm(X_train, y_train)

    if save_models:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(models["logistic_regression"], MODELS_DIR / "logistic_regression_model.joblib")
        joblib.dump(models["random_forest"], MODELS_DIR / "random_forest_model.joblib")
        joblib.dump(models["xgboost"], MODELS_DIR / "xgboost_model.joblib")
        joblib.dump(models["lightgbm"], MODELS_DIR / "lightgbm_model.joblib")
        print(f"[Training] All 4 models successfully saved to {MODELS_DIR}")

    return models

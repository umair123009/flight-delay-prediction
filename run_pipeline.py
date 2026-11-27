"""
End-to-End Orchestrator Pipeline for Flight Delay Prediction & Aviation Analytics.

Executes Stages 1 through 4:
1. Dataset Generation (5,000 simulated records, seed=42)
2. Exploratory Data Analysis & Visualizations
3. Preprocessing, Feature Engineering & Stratified Train-Test Splitting
4. Model Training (Logistic Regression & Random Forest)
5. Model Evaluation, Metric Export & Diagnostic Plot Generation
"""
import sys
import time
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    DEFAULT_SAMPLE_SIZE,
    RANDOM_SEED,
)
from src.data_generator import generate_flight_data
from src.eda import generate_eda_visualizations
from src.preprocessor import prepare_datasets
from src.train import train_all_models
from src.evaluate import evaluate_and_report_all


def run_pipeline():
    start_time = time.time()
    print("=" * 75)
    print(" FLIGHT DELAY PREDICTION & AVIATION DATA ANALYTICS PIPELINE")
    print("=" * 75)

    # -------------------------------------------------------------
    # Stage 1: Data Generation
    # -------------------------------------------------------------
    print("\n>>> STAGE 1: Generating Synthetic Flight Dataset...")
    raw_csv_path = RAW_DATA_DIR / "flight_delay_synthetic_raw.csv"
    raw_df = generate_flight_data(
        n_samples=DEFAULT_SAMPLE_SIZE,
        random_seed=RANDOM_SEED,
        save_path=raw_csv_path,
    )
    delay_count = (raw_df["is_delayed"] == 1).sum()
    print(f"Total simulated flights: {len(raw_df)}")
    print(f"Delayed flights (>= 15 mins): {delay_count} ({delay_count / len(raw_df):.2%})")
    print(f"On-time flights (< 15 mins):  {len(raw_df) - delay_count} ({(len(raw_df) - delay_count) / len(raw_df):.2%})")

    # -------------------------------------------------------------
    # EDA Visualizations
    # -------------------------------------------------------------
    print("\n>>> Generating Aviation Exploratory Visualizations...")
    generate_eda_visualizations(raw_df, FIGURES_DIR)

    # -------------------------------------------------------------
    # Stage 2: Preprocessing and Stratified Splitting
    # -------------------------------------------------------------
    print("\n>>> STAGE 2: Preprocessing and Stratified Splitting (80:20)...")
    X_train, X_test, y_train, y_test, preprocessor = prepare_datasets(
        raw_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        save_artifacts=True,
    )
    print(f"Training feature matrix shape: {X_train.shape}")
    print(f"Testing feature matrix shape:  {X_test.shape}")

    # -------------------------------------------------------------
    # Stage 3: Model Training
    # -------------------------------------------------------------
    print("\n>>> STAGE 3: Model Development & Training...")
    models = train_all_models(X_train, y_train, save_models=True)

    # -------------------------------------------------------------
    # Stage 4: Evaluation & Diagnostics
    # -------------------------------------------------------------
    print("\n>>> STAGE 4: Model Evaluation & Diagnostic Curves...")
    metrics = evaluate_and_report_all(models, X_test, y_test, save_json=True)

    # Summary Display
    print("\n" + "=" * 75)
    print(" EXPERIMENTAL RESULTS SUMMARY (HELD-OUT TEST SET, N = 1000)")
    print("=" * 75)
    header = f"{'Model Name':<28} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<10}"
    print(header)
    print("-" * len(header))
    for key, res in metrics.items():
        print(f"{res['model_name']:<28} | {res['accuracy']:<10.4f} | {res['precision']:<10.4f} | {res['recall']:<10.4f} | {res['f1_score']:<10.4f} | {res['roc_auc']:<10.4f}")
    print("=" * 75)

    elapsed = time.time() - start_time
    print(f"\n[Pipeline Complete] Finished in {elapsed:.2f} seconds.")
    print(f"Models and metrics saved in: {MODELS_DIR}")
    print(f"Figures and charts saved in: {FIGURES_DIR}")


if __name__ == "__main__":
    run_pipeline()

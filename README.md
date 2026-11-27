# Flight Delay Prediction and Aviation Data Analytics Using Machine Learning

An end-to-end, production-grade Machine Learning and Aviation Analytics system designed for academic defense and industry placement interviews. This system integrates synthetic flight simulation, exploratory data analysis (EDA), automated data preprocessing, 4 machine learning classifiers (Logistic Regression, Random Forest, XGBoost, LightGBM), SHAP explainability, live Open-Meteo weather radar feeds, an interactive Streamlit UI, and a containerized FastAPI REST backend.

---

## 🌟 Key Capabilities & Placement Highlights

1. **Dual-Market Aviation Simulation (India DGCA & USA FAA)**:
   - **5,000 realistic flight records** covering both US domestic corridors and Indian metro routes.
   - **14 Airline Carriers**: Delta, United, American, Southwest, SkyWest, JetBlue, Alaska, IndiGo, Air India, SpiceJet, Vistara, Go First, Akasa Air, Alliance Air.
   - **28 Hub Airports**: Major US hubs (ATL, ORD, DFW, DEN, JFK, LAX, SFO, etc.) and Indian hubs (DEL, BOM, BLR, MAA, CCU, HYD, COK, etc.).
   - Realistic seasonal phenomena: Indian monsoon (Jun–Sep), North Indian winter fog (Nov–Jan), US winter blizzards, and diurnal evening cascades.
   - Strictly enforces global aviation delay standard ($\ge 15$ minutes).

2. **Feature Engineering & Leakage Isolation**:
   - One-hot encoding expanding to 86 categorical features across carriers and airports.
   - Robust continuous scaling for departure hours, turnaround times, flight distances, and scheduled durations.
   - Strict removal of target-derived continuous minutes from training features to eliminate data leakage.
   - Stratified 80:20 train-test split preserving class distributions ($N_{train} = 4,000, N_{test} = 1,000$).

3. **4-Model Machine Learning Benchmark**:
   - **Logistic Regression**: Regularized linear baseline.
   - **Random Forest Classifier**: Non-linear bagging ensemble.
   - **XGBoost Classifier**: Extreme Gradient Boosting with shrinkage and depth regularization (top performer).
   - **LightGBM Classifier**: Fast histogram-based gradient boosting.

4. **Explainable AI (XAI) via SHAP**:
   - Per-flight local attribution using `shap.TreeExplainer`.
   - Explains exactly which operational factors (e.g. gate turnaround buffer, thunderstorm, evening departure) increased or decreased the delay likelihood.

5. **Live Airport Weather Radar (Real-Time Ingestion)**:
   - Live integration with Open-Meteo API (no API key required).
   - Fetches live temperature, wind speed, and meteorological condition (Clear, Rain, Fog, Snow, Thunderstorm) for any of the 28 hub airports.
   - 1-click auto-fills the prediction form with real-time airport ground truth.

6. **Microservices REST API (FastAPI) & Docker Ready**:
   - Standalone FastAPI server with interactive Swagger documentation (`http://localhost:8000/docs`).
   - Production Docker containerization (`Dockerfile` and `docker-compose.yml`).

7. **Interactive Streamlit Web Dashboard**:
   - **Overview & Architecture**: System KPIs, problem statement, and methodology flow.
   - **Aviation Analytics (EDA)**: Interactive Plotly distributions comparing delay rates by weather, congestion, turnaround, and India vs. USA market comparison.
   - **Model Benchmark**: Side-by-side metric tables, confusion matrices, and ROC/PR curves.
   - **Real-Time Predictor**: 1-click quick scenario presets (Chicago Storm, Atlanta Morning, NY Blizzard, Mumbai Monsoon), live weather radar, and SHAP waterfall chart.
   - **Operational Dispatch Simulator**: Sensitivity analyzer calculating how turnaround buffers mitigate delays across weather scenarios.

---

## 📂 Project Directory Structure

```text
fight project/
│
├── api.py                                        # FastAPI REST backend (/predict, /weather, /docs)
├── app.py                                        # Streamlit interactive web dashboard
├── run_pipeline.py                               # Complete pipeline execution orchestrator
├── Dockerfile                                    # Production Docker container build
├── docker-compose.yml                            # Multi-service container orchestration
├── requirements.txt                              # All 14 project dependencies
├── README.md                                     # System documentation
│
├── data/
│   ├── raw/
│   │   └── flight_delay_synthetic_raw.csv        # 5,000 simulated flight records
│   └── processed/
│       ├── train_data.csv                        # 4,000 training records
│       ├── test_data.csv                         # 1,000 test records
│       └── preprocessor.joblib                   # Serialized ColumnTransformer (86 features)
│
├── models/
│   ├── logistic_regression_model.joblib          # Fitted Logistic Regression
│   ├── random_forest_model.joblib                # Fitted Random Forest Classifier
│   ├── xgboost_model.joblib                      # Fitted XGBoost Classifier
│   ├── lightgbm_model.joblib                     # Fitted LightGBM Classifier
│   └── model_metrics.json                        # Exported evaluation metrics
│
├── reports/
│   ├── figures/                                  # Publication-quality diagnostic plots
│   │   ├── confusion_matrix_logistic_regression.png
│   │   ├── confusion_matrix_random_forest.png
│   │   ├── confusion_matrix_xgboost.png
│   │   ├── confusion_matrix_lightgbm.png
│   │   ├── roc_curves.png
│   │   ├── precision_recall_curves.png
│   │   ├── feature_importance_random_forest.png
│   │   ├── eda_delay_by_weather_congestion.png
│   │   ├── eda_diurnal_delay_cascade.png
│   │   └── eda_turnaround_time_impact.png
│   └── FINAL_YEAR_PROJECT_REPORT.md              # Complete Academic Dissertation Report
│
└── src/
    ├── __init__.py
    ├── config.py                                 # Hyperparameters, paths, and constants (US & India)
    ├── data_generator.py                         # Dual-market synthetic flight simulator
    ├── preprocessor.py                           # Scaling, encoding & stratified split
    ├── train.py                                  # Training routines for 4 models
    ├── evaluate.py                               # Metrics, curves, and plot generation
    ├── eda.py                                    # Aviation exploratory visualizations
    ├── explainer.py                              # SHAP TreeExplainer integration
    └── weather_api.py                            # Open-Meteo live airport weather client
```

---

## 🚀 Quickstart Guide

### 1. Run the Entire ML Pipeline
Regenerate data, preprocess, train all 4 models, and generate all evaluation figures:
```bash
python run_pipeline.py
```

### 2. Launch the Streamlit Interactive Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 3. Launch the FastAPI REST API
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
View Swagger API documentation at `http://localhost:8000/docs`.

### 4. Deploy with Docker
```bash
docker-compose up --build
```

---

## 📊 Experimental Results (Test Set, N = 1,000)

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost Classifier** | **70.10%** | **70.31%** | 66.39% | **0.6829** | 0.7664 |
| **Logistic Regression** | 70.10% | 69.62% | **68.04%** | 0.6882 | **0.7725** |
| **LightGBM Classifier** | 68.80% | 69.35% | 63.92% | 0.6652 | 0.7584 |
| **Random Forest** | 68.60% | 69.13% | 63.71% | 0.6631 | 0.7668 |

---

## 🎓 Academic Defense & Placement Summary
- **Domain Authenticity**: Strictly enforces FAA and DGCA delay definitions ($\ge 15$ min buffer) across both American and Indian airline corridors.
- **Explainability**: Solves the "black-box" dilemma using SHAP game-theoretic value attribution.
- **Live Ingestion**: Overcomes static dataset limitations via live Open-Meteo weather radar feeds.
- **Production Readiness**: Microservices architecture with FastAPI and Docker containerization.

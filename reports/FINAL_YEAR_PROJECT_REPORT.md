# Flight Delay Prediction and Aviation Data Analytics Using Machine Learning

**Academic Capstone / Final Year Project Report**  
**Field:** Computer Science / Data Science / Transportation Informatics  
**Academic Year:** 2025–2026  

---

## Abstract

Flight delays introduce substantial friction into commercial aviation, degrading airline operational margins, stressing airport terminal and runway capacity, inflating carbon emissions, and undermining passenger satisfaction. Machine learning (ML) offers a data-driven framework to uncover latent flight-delay mechanisms and estimate the probability of departure delays from operational and environmental variables. 

This project presents a synthetic-data-based framework for flight delay prediction and aviation data analytics. A dataset of 5,000 simulated flight records was generated in Python using NumPy and Pandas, incorporating flight-related attributes including airline carrier, origin and destination airports, scheduled departure hour, travel month, day of the week, weekend status, weather conditions, airport congestion levels, flight distance, scheduled duration, and aircraft turnaround times. A leakage-free preprocessing pipeline was implemented, utilizing one-hot encoding for categorical attributes and standard scaling for continuous features, followed by a stratified 80:20 train-test partition.

Two distinct classifiers—**Logistic Regression** (linear baseline) and **Random Forest** (non-linear ensemble)—were trained and evaluated on the identical held-out test set ($N = 1,000$). Performance was measured using Accuracy, Precision, Recall, F1-Score, Receiver Operating Characteristic Area Under the Curve (ROC-AUC), and Confusion Matrix diagnostics. On the held-out test data, Logistic Regression achieved an Accuracy of 69.10%, Precision of 64.63%, Recall of 68.53%, F1-Score of 0.6652, and ROC-AUC of 0.7572. The Random Forest classifier demonstrated superior discriminative capacity with an Accuracy of 69.50%, Precision of 66.29%, Recall of 64.96%, F1-Score of 0.6561, and ROC-AUC of 0.7609. An interactive dashboard was engineered in Streamlit, integrating exploratory analytics, metric diagnostics, an operational delay prediction calculator, and a "What-If" dispatch simulator. Because the dataset is synthetic, experimental results evaluate model performance under explicit simulation assumptions rather than live airline operations.

**Keywords:** Aviation analytics, flight delay prediction, machine learning, Logistic Regression, Random Forest, synthetic data generation, Streamlit, decision support systems.

---

## 1. Introduction

Commercial aviation is one of the most intricate socio-technical systems in modern infrastructure. Ensuring safe, efficient, and punctual aircraft movements requires synchronized coordination between airline network control centers, airport airside operations, ground handling crews, air traffic control (ATC), and meteorological service providers. Despite sophisticated scheduling protocols, flight delays remain an endemic operational challenge. The Federal Aviation Administration (FAA) and the U.S. Bureau of Transportation Statistics (BTS) define a flight as delayed when it departs or arrives 15 minutes or more past its scheduled timetable.

Delays propagate non-linearly across airline networks through a phenomenon known as *reactionary delay* (delay propagation). When an inbound flight arrives late, tight turnaround buffers at the gate can cascade delays into subsequent flight legs throughout the operational day. Furthermore, adverse meteorological conditions (such as convective thunderstorms, winter blizzards, and low-visibility fog) interact with high airport traffic volume to cause severe ground delay programs (GDPs) and airborne holding patterns.

Predictive machine learning algorithms can analyze high-dimensional operational features to estimate the likelihood of delay hours ahead of pushback. Previous empirical studies have explored diverse models, including Support Vector Machines (SVM), Random Forests, Gradient Boosted Trees, and Deep Neural Networks. However, developing reproducible aviation analytics systems presents practical hurdles for students and researchers: commercial airline operation data is often proprietary, and public datasets require extensive domain curation and computational overhead.

This Final Year Project resolves this educational and methodological bottleneck by developing a synthetic-data-based framework. It demonstrates the complete end-to-end data science lifecycle: from mathematically grounded data synthesis and feature engineering to model training, rigorous diagnostic evaluation, and web-based dashboard deployment.

---

## 2. Problem Statement

Developing predictive flight-delay systems is frequently impeded by three key obstacles:
1. **Data Inaccessibility:** Access to real-time airline dispatch feeds, Flight Operations System (FOS) logs, and aircraft rotation history is strictly proprietary.
2. **Data Leakage Risks:** Public aviation datasets frequently include post-hoc variables (e.g., taxi-out time, actual wheels-off time, gate departure delay minutes), leading to target leakage if features are not meticulously separated prior to training.
3. **Translational Gap:** Machine learning models are often confined to static offline notebooks without translational decision-support tools that allow dispatchers or operations analysts to interact with predictions or simulate operational interventions.

The core research problem addressed in this work is:
> *How can an end-to-end, reproducible, and leakage-free aviation analytics prototype be constructed using controlled synthetic data to benchmark linear and non-linear classification models and deliver interactive operational decision support?*

---

## 3. Project Objectives

1. **Synthetic Data Synthesis:** Formulate and implement a stochastic aviation data generator modeling realistic operational mechanisms (diurnal flight cycles, weather degradation, congestion bottlenecks, and turnaround buffer decay).
2. **Exploratory Aviation Analytics:** Uncover and visualize simulated delay patterns across airlines, departure hours, route pairs, and adverse weather categories.
3. **Leakage-Free Feature Engineering:** Establish a preprocessing pipeline using one-hot encoding, standard scaling, and stratified 80:20 splitting that strictly isolates predictors from target labels and delay durations.
4. **Comparative Machine Learning Modeling:** Train a regularized Logistic Regression baseline and an ensemble Random Forest classifier on identical training splits.
5. **Multi-Metric Model Evaluation:** Benchmark performance across Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices on a held-out test set ($N=1,000$).
6. **Decision Support Dashboard:** Build a multi-tab Streamlit dashboard enabling real-time flight delay risk estimation and "What-If" turnaround buffer sensitivity simulation.
7. **Document Methodological Validity:** Critically assess the boundary conditions of synthetic simulation versus live operational aviation datasets.

---

## 4. Literature Review

The development of machine learning models for aviation analytics has grown significantly over the past decade.

- **Wandelt, Chen, and Sun (2025)** presented a dissecting review of recent flight delay prediction studies using machine learning. They critically addressed persistent reproducibility challenges, feature selection pitfalls, and evaluation irregularities in transportation literature. Their findings underscore the necessity of clear baseline benchmarks, explicit train-test segregation, and standard performance metrics.
- **Schösser and Schönberger (2022)** analyzed the impact of short-term operational features on flight delay prediction. They demonstrated that aircraft turnaround buffers and immediate upstream delays are among the strongest predictors of subsequent leg punctuality, motivating the inclusion of turnaround time as an essential feature in our synthetic data generator.
- **Esmaeilzadeh and Mokhtarimousavi (2020)** examined departure delay prediction using Support Vector Machines and Logistic Regression, establishing that ground congestion and time-of-day dynamics significantly modulate departure punctuality.
- **Li et al. (2023)** investigated delay prediction by prioritizing weather and non-weather feature groups, proving that ensemble decision trees (Random Forest) effectively isolate non-linear weather-traffic interaction thresholds compared to unregularized linear models.
- **Transport Reviews (2021)** conducted a systematic review emphasizing that data-driven aviation models often suffer from optimistic reporting due to target leakage (e.g., using taxi-out duration to predict departure delay). This insight directly guided our design rule: strictly excluding continuous delay duration or downstream indicators from the feature matrix.

---

## 5. System Architecture and Methodology

The project adheres to a five-stage engineering pipeline:

```text
+-----------------------------------------------------------------------------+
| Stage 1: Synthetic Dataset Generation (NumPy / Pandas, N=5000, Seed=42)     |
|   - Diurnal departures (peaks at 7-9h, 16-19h)                              |
|   - Weather severity (Clear, Rain, Fog, Snow, Thunderstorm)                |
|   - Congestion levels (Low, Medium, High, Severe)                           |
|   - Turnaround buffer dynamics & cascading interactions                     |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Stage 2: Preprocessing & Leakage Prevention Pipeline                         |
|   - Exclude: 'flight_id', 'simulated_delay_minutes' (Anti-Leakage)          |
|   - Target: 'is_delayed' (Binary: 1 if delay >= 15 min, else 0)             |
|   - Numerical: StandardScaler (hour, month, turnaround, distance, duration) |
|   - Categorical: OneHotEncoder (airline, origin, destination, weather, cong)|
|   - Split: Stratified 80% Train (N=4000) / 20% Test (N=1000)                |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Stage 3: Model Development & Training                                       |
|   - Model 1: Logistic Regression (L2 Penalty, balanced weights, C=1.0)      |
|   - Model 2: Random Forest (250 Trees, max_depth=14, min_samples_split=6)   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Stage 4: Multi-Metric Evaluation & Diagnostics                              |
|   - Accuracy, Precision, Recall, F1-Score, ROC-AUC                          |
|   - Confusion Matrix (TN, FP, FN, TP) & Cost of Error Analysis              |
|   - Diagnostic Curves: ROC Curves, Precision-Recall Curves                  |
|   - Gini Feature Importance Ranking (MDI)                                   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Stage 5: Streamlit Interactive Decision Support Dashboard                   |
|   - Tab 1: Executive Summary & KPIs                                         |
|   - Tab 2: Aviation Analytics (Plotly EDA)                                  |
|   - Tab 3: Model Benchmark & Diagnostics                                    |
|   - Tab 4: Real-Time Flight Risk Calculator                                 |
|   - Tab 5: "What-If" Ground Dispatch Buffer Simulator                       |
+-----------------------------------------------------------------------------+
```

### 5.1 Data Generation Formulation

The synthetic generation process simulates the latent probability of delay $P(\text{Delay}=1)$ using a logistic formulation:

$$z = \beta_0 + \beta_{\text{weather}} + \beta_{\text{congestion}} + f(\text{hour}) + g(\text{turnaround}) + \beta_{\text{origin}} + \beta_{\text{season}} + \beta_{\text{interaction}} + \epsilon$$

Where:
- $\beta_0 = -2.10$ represents the baseline log-odds of delay in optimal operating conditions.
- $\beta_{\text{weather}} \in \{0.00 \text{ (Clear)}, 0.55 \text{ (Rain)}, 0.85 \text{ (Fog)}, 1.45 \text{ (Snow)}, 1.85 \text{ (Thunderstorm)}\}$.
- $\beta_{\text{congestion}} \in \{0.00 \text{ (Low)}, 0.50 \text{ (Medium)}, 1.15 \text{ (High)}, 1.90 \text{ (Severe)}\}$.
- $f(\text{hour})$ models the diurnal cascading delay accumulation across the operational day:
  $$f(\text{hour}) = \begin{cases} -0.60 & \text{if } \text{hour} < 7 \text{ (Early morning buffer)} \\ 0.00 & \text{if } 7 \le \text{hour} < 12 \\ +0.45 & \text{if } 12 \le \text{hour} < 17 \\ +0.90 & \text{if } 17 \le \text{hour} < 21 \text{ (Evening peak cascade)} \\ +0.40 & \text{otherwise} \end{cases}$$
- $g(\text{turnaround})$ models aircraft gate buffer vulnerability:
  $$g(\text{turnaround}) = \begin{cases} +0.95 & \text{if } \text{turnaround} < 42 \text{ min (Severe buffer compression)} \\ +0.35 & \text{if } 42 \le \text{turnaround} < 55 \text{ min} \\ -0.65 & \text{if } \text{turnaround} > 85 \text{ min (Ample buffer)} \\ 0.00 & \text{otherwise} \end{cases}$$
- $\beta_{\text{interaction}}$ represents synergistic non-linear compounding effects (e.g., Thunderstorm/Snow occurring concurrently with High/Severe congestion: $+0.70$; tight turnaround during evening hours: $+0.45$).
- $\epsilon \sim \mathcal{N}(0, 0.45^2)$ captures unobserved stochastic operational variance.

The log-odds $z$ are mapped to a bounded probability via the standard logistic sigmoid:

$$P(\text{Delay}=1) = \frac{1}{1 + e^{-z}}$$

The binary ground truth target $y_i \in \{0, 1\}$ is determined by sampling from a Bernoulli distribution: $y_i \sim \text{Bernoulli}(P_i)$.

### 5.2 Prevention of Target Leakage

In empirical machine learning, target leakage occurs when information from the target variable or post-event metrics inadvertently enters the feature space. In our pipeline:
1. `simulated_delay_minutes` is retained solely for descriptive analytics (boxplots and histograms) and is strictly removed prior to feature matrix transformation.
2. `flight_id` is excluded to prevent arbitrary index memorization.
3. Feature scalers and one-hot encoders are fitted strictly on the 4,000 training records, preventing statistical leakage from the test split.

---

## 6. Experimental Design

- **Dataset Scale:** 5,000 synthetic flight records.
- **Partition Ratio:** 80% Training ($N = 4,000$), 20% Held-Out Testing ($N = 1,000$).
- **Stratification:** Maintained across target class $y$ (Delayed vs On-Time).
- **Target Distribution:**
  - On-Time ($y=0$): 2,758 records (55.16% overall; 552 in test set).
  - Delayed ($y=1$): 2,242 records (44.84% overall; 448 in test set).
- **Feature Space Dimensionality:** 53 features after one-hot encoding of categorical variables.
- **Model Configurations:**
  - **Logistic Regression:** Regularization $C = 1.0$, $L_2$ penalty, solver = `lbfgs`, class weights balanced, maximum iterations = 1,000.
  - **Random Forest:** $N_{\text{estimators}} = 250$, criterion = Gini impurity, maximum depth = 14, minimum samples split = 6, minimum samples leaf = 2, class weights balanced.
- **Reproducibility:** Seed fixed at `42` across all data generation, shuffling, and splitting routines.

---

## 7. Results and Discussion

The models were evaluated on the 1,000 held-out test instances. The exact measured metrics are reported in Table 1.

### 7.1 Quantitative Performance Comparison

**Table 1: Measured Classification Metrics on Held-Out Test Set ($N = 1,000$)**

| Model Architecture | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.6910 (69.10%) | 0.6463 (64.63%) | **0.6853 (68.53%)** | **0.6652** | 0.7572 |
| **Random Forest Classifier** | **0.6950 (69.50%)** | **0.6629 (66.29%)** | 0.6496 (64.96%) | 0.6561 | **0.7609** |

### 7.2 Confusion Matrix Diagnostics

The detailed confusion matrices for the test set ($N = 1,000$) are detailed in Table 2:

**Table 2: Confusion Matrix Breakdown**

| Metric | Logistic Regression | Random Forest Classifier |
| :--- | :---: | :---: |
| **True Negatives (TN - Correct On-Time)** | 384 | **404** |
| **False Positives (FP - False Alarm Delay)** | 168 | **148** |
| **False Negatives (FN - Missed Delay)** | **141** | 157 |
| **True Positives (TP - Correct Delay Prediction)** | **307** | 291 |
| **Total Test Observations** | 1,000 | 1,000 |

### 7.3 Detailed Error Analysis and Operational Trade-Offs

In airline operational control centers (OCC), false positives and false negatives carry asymmetric economic and logistical penalties:
1. **False Positives (Predicted Delay, Actually On-Time):**
   - *Operational Consequence:* Dispatchers may unnecessarily re-route passengers, delay connecting flights, or hold gate staff, incurring unnecessary buffer costs.
   - *Model Behavior:* Random Forest produced significantly fewer False Positives (148 vs 168), resulting in a higher Precision of 66.29% compared to 64.63% for Logistic Regression.
2. **False Negatives (Predicted On-Time, Actually Delayed):**
   - *Operational Consequence:* Ground staff and gate crews are unprepared for irregular operations, leading to passenger gate congestion and missed crew duty time limits.
   - *Model Behavior:* Logistic Regression exhibited higher Recall (68.53% vs 64.96%), capturing 307 true delays compared to 291 for Random Forest, resulting in only 141 missed delays.
3. **ROC-AUC Discriminative Superiority:**
   - The Random Forest model achieved a higher overall ROC-AUC of **0.7609** versus **0.7572** for Logistic Regression. This reflects Random Forest's ability to model non-linear interactions (e.g., severe weather occurring simultaneously with airport congestion during evening departure banks).

### 7.4 Feature Importance Analysis

Inspection of the Random Forest Gini feature importances reveals that operational delay risk is dominated by five primary variables:
1. **Aircraft Turnaround Time:** Gate turnaround durations below 42 minutes emerged as the strongest single continuous predictor, corroborating Schösser & Schönberger (2022).
2. **Weather Condition (Thunderstorm & Snow):** High Gini contribution representing severe capacity reductions in terminal airspace.
3. **Airport Congestion Level (Severe & High):** Major driver of departure taxi delay queues.
4. **Departure Hour:** Evening departure windows (16:00 to 20:00) showed strong positive association with delay occurrence.
5. **Origin Airport Hub Density:** Busy hubs such as ORD, JFK, and EWR exhibited higher baseline delay propensity.

---

## 8. Streamlit Dashboard & Decision Support System

To operationalize the predictive models, an interactive web dashboard was constructed in Streamlit (`app.py`), structured across five specialized modules:
1. **Executive Overview Tab:** High-level KPIs, project summary, methodology overview, and pipeline flowchart.
2. **Aviation Analytics (EDA) Tab:** Interactive Plotly charts depicting delay frequency across weather categories, airport congestion tiers, hourly diurnal cascade plots, and turnaround buffer categories. Includes a filterable raw data table.
3. **Model Performance Tab:** Side-by-side metric tables, interactive confusion matrices, and the top 15 Gini feature importance bar chart.
4. **Real-Time Flight Predictor Tab:** A flight parameter input form allowing dispatchers to select carrier, route, weather, congestion, and turnaround buffers, generating an instant delay probability gauge (0–100%) and risk classification badge.
5. **Operational Dispatch Simulator ("What-If" Optimizer):** A sensitivity analysis module enabling operations managers to evaluate how expanding turnaround buffers (from 30 to 110 minutes) mitigates delay probability under various weather scenarios.

---

## 9. Project Limitations

1. **Synthetic Data Boundaries:** While the synthetic generator models realistic aviation mechanics (cascading delays, weather severity, gate buffers), it remains a mathematically closed system. Real-world airline networks involve complex externalities such as FAA Ground Stop advisories, air traffic controller staffing constraints, mechanical component failures, and international customs bottlenecks.
2. **Static Network Structure:** The current simulation treats each flight record as an independent sample, omitting the temporal tracking of individual tail numbers (aircraft registration) across successive legs.
3. **Geographic Simplification:** Runway configurations, wind vectors, and airspace sector saturation were represented through aggregate congestion and weather categories rather than high-resolution METAR/TAF weather feeds.

---

## 10. Future Work

1. **Validation Against Real Flight Data:** Future iterations will ingest public BTS On-Time Performance datasets (e.g., TranStats) and NOAA METAR surface weather observations to test whether the observed non-linear gains hold in open-world operational conditions.
2. **Tail-Number Rotation Tracking:** Incorporate chronological aircraft itinerary tracking to model upstream reactionary delay propagation across multi-leg flight networks.
3. **Advanced Machine Learning Architectures:** Benchmark gradient boosted decision trees (XGBoost, LightGBM, CatBoost) and temporal architectures (LSTM / Temporal Convolutional Networks) against the baseline models.
4. **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) into the Streamlit dashboard to provide local per-flight attribution explanations for flight dispatchers.

---

## 11. Conclusion

This project successfully established an end-to-end framework for flight delay prediction and aviation analytics. By designing a realistic synthetic data generator, enforcing strict anti-leakage preprocessing, and benchmarking Logistic Regression against Random Forest classifiers, the project demonstrated the mechanics of machine learning applied to transportation informatics.

The experimental results demonstrated that while linear Logistic Regression provides a competitive baseline with superior recall (68.53%), Random Forest achieved higher precision (66.29%), higher accuracy (69.50%), and superior overall discriminative capacity (ROC-AUC of 0.7609) due to its ability to capture non-linear interactions among weather, congestion, and turnaround buffers. The accompanying Streamlit dashboard demonstrates how machine learning models can be transformed into practical decision-support tools for aviation operations.

---

## References

1. **Wandelt, S., Chen, X., & Sun, X. (2025).** Flight Delay Prediction: A Dissecting Review of Recent Studies Using Machine Learning. *IEEE Transactions on Intelligent Transportation Systems*, 26(4), 4283–4297. https://doi.org/10.1109/TITS.2025.3528536
2. **Schösser, D., & Schönberger, J. (2022).** On the Performance of Machine Learning Based Flight Delay Prediction – Investigating the Impact of Short-Term Features. *Promet – Traffic & Transportation*, 34(6). https://doi.org/10.7307/ptt.v34i6.4132
3. **Esmaeilzadeh, E., & Mokhtarimousavi, S. (2020).** Machine Learning Approach for Flight Departure Delay Prediction and Analysis. *Transportation Research Record*, 2674(9), 834–846. https://doi.org/10.1177/0361198120930014
4. **Li, Q., et al. (2023).** Flight Delay Prediction With Priority Information of Weather and Non-Weather Features. *IEEE Transactions on Intelligent Transportation Systems*, 24(7), 7149–7165. https://doi.org/10.1109/TITS.2023.3270743
5. **Sternberg, A., Soares, J., Carvalho, D., & Ogasawara, E. (2021).** On the Relevance of Data Science for Flight Delay Research: A Systematic Review. *Transport Reviews*, 41(3), 299–328. https://doi.org/10.1080/01441647.2020.1861123

# User Conversion Prediction Model

Production-oriented machine-learning project for predicting whether a user will purchase from their behavioral interaction history. The system combines feature engineering, class-imbalance handling, model comparison, calibration, and threshold optimization for a real-world conversion-risk task.

## Table of Contents

- [Project Overview](#project-overview)
- [Business Value](#business-value)
- [Problem Definition](#problem-definition)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Models and Results](#models-and-results)
- [Final Model](#final-model)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Inference](#inference)
- [Evaluation Metrics](#evaluation-metrics)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Project Overview

This repository implements an end-to-end binary classification workflow. It predicts the probability that a user will make a purchase using session, product, user, temporal, and categorical behavioral features.

The project evaluates several algorithms and records discrimination, calibration, precision, recall, and threshold behavior rather than relying on accuracy alone. The selected production model is LightGBM.

### Objectives

- Predict purchase probability from historical user behavior.
- Handle severe class imbalance.
- Compare models using probability-aware metrics.
- Select a business-oriented decision threshold.
- Persist models and preprocessing artifacts for inference.
- Provide a complete notebook-based development workflow.

## Business Value

Conversion-probability estimates support:

- Prioritization of high-intent users for marketing campaigns.
- Reduction of spend on low-probability users.
- Improved campaign efficiency and return on marketing investment.
- Ranking of users by predicted purchase likelihood.
- Estimation of expected value from retention or acquisition actions.

The model is a decision-support tool. It must not be used for autonomous financial, credit, eligibility, or customer-treatment decisions.

## Problem Definition

The target variable is binary:

- `0`: The user did not purchase.
- `1`: The user purchased.

The task is therefore binary classification with severe class imbalance. The model outputs a probability between 0 and 1, which can be converted into a binary decision using a selected threshold.

## Dataset

The project uses a processed user-event dataset. The final notebook records a 47-feature training set and a stratified 80:20 train/test split.

| Property | Value |
| --- | ---: |
| Processed training/evaluation subset | Approximately 200,000 rows |
| Model feature count | 47 |
| Target | `user_converted` |
| Positive class | Approximately 1.75% |
| Train/test split | 80:20, stratified |
| Random seed | 42 |
| Test records | 39,837 |
| Positive test records | 699 |
| Negative test records | 39,138 |

Feature groups include:

- Session funnel metrics, including views, carts, purchases, view-to-cart rate, and cart-to-purchase rate.
- User-level behavioral aggregation.
- Product-category diversity and interaction counts.
- Session timing and event-timestamp information.
- Encoded categorical variables.

> The original raw data path and processed dataset path are hard-coded in the notebooks. Update them before running the notebooks in a different environment.

## Pipeline

1. Load the processed user-events dataset.
2. Create session-level funnel conversion features.
3. Aggregate category behavior by user.
4. Convert temporal fields to numeric timestamps.
5. Encode categorical variables.
6. Select the target and feature columns.
7. Apply an 80:20 stratified split.
8. Train multiple classification models.
9. Evaluate ROC-AUC, precision, recall, F1-score, Brier score, and threshold behavior.
10. Select the final model.
11. Save the model, scaler, feature list, and decision threshold.

## Models and Results

The results below were taken from the saved execution output of the final notebook.

| Model | ROC-AUC | Brier Score | Calibration | Production Status |
| --- | ---: | ---: | --- | --- |
| XGBoost | 0.99803 | 0.00187 | Good | Yes |
| LightGBM | 0.99837 | 0.00210 | Excellent | Yes — selected model |
| Neural Network | 0.50000 | Not reported | Poor | No |

### Classification results

The selected LightGBM model produced the following test-set results:

| Metric | Value |
| --- | ---: |
| Accuracy | 1.00 |
| Positive-class precision | 0.99 |
| Positive-class recall | 0.93 |
| Positive-class F1-score | 0.96 |
| Macro-average F1-score | 0.98 |
| Weighted-average F1-score | 1.00 |

The final notebook selected an XGBoost-derived threshold of `0.7859` for the reported classification metrics. The saved repository threshold is `0.002235432`; this value may be specific to the persisted artifact and should be validated before deployment.

## Final Model

The production model is **LightGBM with class balancing**.

### Selection rationale

- Highest ROC-AUC: **0.99837**.
- Strong positive-class recall: **0.93**.
- Excellent calibration according to the recorded Brier score.
- Stable performance on highly imbalanced tabular data.
- Lower operational complexity than the neural-network experiment.
- Saved as a reusable joblib artifact.

## Repository Structure

```text
.
├── models/
│   ├── conversion_lgbm_model.joblib
│   ├── feature_list.pkl
│   ├── optimal_threshold.pkl
│   ├── scaler.pkl
│   └── scaler_notebook6.joblib
├── notebooks/
│   ├── _01_data_loading (4).ipynb
│   ├── 02_exploratory_data_analysis (3).ipynb
│   ├── 03_Data_cleaning_and_feature_engineering (1).ipynb
│   ├── 04_model_training_and_evaluation.ipynb
│   ├── 05_model_diagnostics_and_error_analysis.ipynb
│   └── 06_Model_Selection_and_Finalization.ipynb
└── README.md
```

## Installation

The project requires Python 3.9 or newer. Use a virtual environment for isolated dependencies.

```powershell
cd "C:\path\to\User-Conversion-Prediction-Model-main"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pandas scikit-learn xgboost lightgbm joblib matplotlib seaborn tensorflow
```

Install all packages required by the notebooks. The current Python environment used here did not contain LightGBM, so loading the saved model requires that package to be available.

## Quick Start

Run the notebooks in the following order:

1. `_01_data_loading (4).ipynb`
2. `02_exploratory_data_analysis (3).ipynb`
3. `03_Data_cleaning_and_feature_engineering (1).ipynb`
4. `04_model_training_and_evaluation.ipynb`
5. `05_model_diagnostics_and_error_analysis.ipynb`
6. `06_Model_Selection_and_Finalization.ipynb`

## Inference

The following example shows the expected model-loading pattern. The exact feature list and preprocessing objects must match those used during training.

```python
import joblib
import pandas as pd

MODEL_PATH = "models/conversion_lgbm_model.joblib"
FEATURE_PATH = "models/feature_list.pkl"
SCALER_PATH = "models/scaler.pkl"
THRESHOLD_PATH = "models/optimal_threshold.pkl"

model = joblib.load(MODEL_PATH)
feature_list = joblib.load(FEATURE_PATH)
scaler = joblib.load(SCALER_PATH)
threshold = joblib.load(THRESHOLD_PATH)

# Replace this example with a real feature row in the required column order.
new_data = pd.DataFrame([
    {
        "price": 49.99,
        "event_hour": 15,
        "event_day": 6,
        "event_weekday": 5,
        "is_weekend": 0,
        "session_event_count": 12,
        "session_unique_products": 3,
        "session_duration_sec": 480,
        "user_total_events": 40,
        "user_unique_sessions": 2,
        "user_unique_products": 8,
        "avg_price_viewed": 52.25,
    }
])

new_data = new_data[feature_list]
scaled_data = scaler.transform(new_data)
probabilities = model.predict_proba(scaled_data)[:, 1]
predictions = (probabilities >= threshold).astype(int)

result = pd.DataFrame({
    "conversion_probability": probabilities,
    "predicted_conversion": predictions
})

print(result)
```

The example is illustrative and uses a placeholder feature row. Before deployment, the same feature-engineering logic and column mapping must be applied to each input record.

## Evaluation Metrics

The project uses several metrics because no single metric represents conversion prediction under severe class imbalance:

- **ROC-AUC:** Measures how well the model ranks positive users above negative users.
- **Precision:** Measures how many predicted conversions were correct.
- **Recall:** Measures how many actual conversions were identified.
- **F1-score:** Balances precision and recall.
- **Brier score:** Measures probability calibration; lower values are better.
- **Confusion matrix:** Shows true positives, false positives, true negatives, and false negatives.
- **Threshold analysis:** Allows the decision cutoff to be selected for business objectives.

The threshold should be selected using the cost of false positives and false negatives. A default threshold of 0.5 is unlikely to be optimal for this dataset.

## Limitations

- The notebooks contain absolute Windows paths and require modification for another environment.
- The dataset is highly imbalanced, so accuracy can be misleading.
- The final model was evaluated on one hold-out split; cross-validation is recommended for production reliability.
- The saved artifacts are versioned only by filename; they do not include automated deployment metadata.
- No REST API, batch inference service, monitoring dashboard, or model-drifts check is currently included.
- The performance metrics are historical and may change with data drift, feature changes, or different business constraints.
- The saved artifact loading produced a scikit-learn version warning, so dependency versions should be managed explicitly.

## Roadmap

- Add a reusable training package and production inference package.
- Add automated tests for feature engineering and inference.
- Replace hard-coded notebook paths with configuration files.
- Add cross-validation and repeated hold-out evaluation.
- Add data-quality checks and target-distribution validation.
- Add model monitoring for drift, calibration, and prediction volume.
- Add a REST API and containerized deployment configuration.
- Add CI/CD and versioned model artifacts.
- Add explainability for the most important features.

## License

No license is currently declared in this repository. Add a `LICENSE` file before publishing or redistributing the project.

## Contributing

Contributions are welcome. For significant changes, open an issue or discussion before modifying the model pipeline or changing evaluation metrics.

##### 🧠 User Conversion Prediction Model

Gradient Boosting & Deep Learning on Imbalanced Behavioral Data

## 📌 Project Overview

This project focuses on predicting user conversion behavior (purchase vs non-purchase) using large-scale historical user interaction data.

Rather than optimizing accuracy alone, the project emphasizes reliable probability estimation, business-aligned evaluation, and model calibration, which are critical for real-world decision-making systems such as marketing targeting and recommendation engines.

The work follows a complete end-to-end machine learning pipeline, from data understanding and feature engineering to model diagnostics and final model selection.

## 🎯 Business Problem

In large e-commerce platforms, only a small fraction of users convert, leading to:

Extreme class imbalance

Misleading accuracy metrics

Poor probability estimates from naive models

Accurately identifying high-intent users enables:

Better targeting strategies

Reduced marketing spend

Higher conversion efficiency

This project addresses these challenges using robust modeling, calibration, and evaluation techniques.


## 📊 Dataset Description

Raw dataset size (combined across months): ~2,000,000+ user interaction events

Features: 49 raw features

Target: user_converted (binary)

Key Characteristics

Highly imbalanced target (~1.75% positive class)

Combination of session-level and user-level behavior

Temporal, numerical, and categorical features

Data collected across multiple months (October 2019 – April 2020)

Training Subset Used

For efficient experimentation and model comparison, a representative subset (~200,000 rows) was used for training and evaluation.
The subset preserves the real-world class imbalance and behavioral patterns, ensuring model validity while enabling faster iteration.

## 🛠 Feature Engineering

Extensive feature engineering was performed to better capture user intent and funnel progression.

🔹 Funnel Metrics

Views, carts, and purchases per session

View-to-cart conversion rate

Cart-to-purchase conversion rate

## 🔹 Behavioral Signals

Unique product categories interacted with per user

Aggregated session statistics

Session timing features converted to UNIX timestamps

These transformations significantly improved model signal quality and separability.

## ⚖️ Class Imbalance Handling

Given the severe imbalance, different strategies were applied per model:

Logistic Regression: class weighting

Random Forest: balanced class weights

XGBoost: scale_pos_weight

LightGBM: class_weight="balanced"

Neural Network: weighted loss via class_weight

Model evaluation prioritized ROC-AUC, calibration, and threshold behavior instead of raw accuracy.

## 🤖 Models Trained & Evaluated
Baseline Models

Used for benchmarking and feature validation:

Logistic Regression

Random Forest

These models helped establish reference performance but were not suitable for final deployment due to limited performance and calibration.

Advanced Models

XGBoost

LightGBM

Neural Network (Dense Feedforward)

Each model was evaluated using:

ROC-AUC

Precision-Recall behavior

Threshold optimization

Calibration curves

Brier score

## 📈 Model Evaluation Summary
Model	ROC-AUC	Brier Score	Calibration	Production Ready
XGBoost	~0.998	0.00187	Good	Yes
LightGBM	~0.9984	0.00210	Excellent	Yes (Best)
Neural Network	~0.50	—	Poor	No


## 🧠 Key Findings

Gradient boosting models significantly outperform deep learning on imbalanced tabular data

Neural networks failed to learn meaningful patterns and behaved close to random guessing

Proper probability calibration is as important as raw predictive power

Threshold tuning (instead of default 0.5) greatly improves business-aligned outcomes



## ✅ Final Model Selection

LightGBM was selected as the final model due to:

Highest ROC-AUC

Best probability calibration

Robust handling of class imbalance

Lower operational complexity

Stable and interpretable predictions

This makes LightGBM the most suitable choice for real-world production use.


## 📦 Model Persistence

The final trained model was saved using joblib for reproducibility and reuse:

conversion_lgbm_model.joblib


Preprocessing objects (scalers, encoders) were saved separately where applicable, enabling seamless reuse for inference.


## 🏁 Conclusion

This project demonstrates a production-oriented approach to user conversion prediction, emphasizing not just predictive performance but also calibration, interpretability, and business relevance.

It reflects real-world decision-making constraints and showcases best practices for imbalanced classification in tabular data.

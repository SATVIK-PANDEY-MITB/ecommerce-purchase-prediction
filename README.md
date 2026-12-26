# User Conversion Intelligence

Predicting e-commerce purchases from imbalanced user behaviour data with gradient boosting and deep learning.

The project covers the full workflow: loading data, exploring it, engineering features, comparing five models, and checking calibration and decision thresholds. **LightGBM is the selected model, with a ROC-AUC of 0.998 on the project's test split.**

> **Read this with the score:** some input features contain information about the purchase itself (target leakage), so 0.998 overstates how well the model would predict future purchases. See [Limitations](#limitations).

## Business problem

Only a small share of shoppers buy. Identifying likely buyers can help a business:

- target marketing at the right people
- spend less on people unlikely to buy
- understand which behaviour goes with a purchase

The target, `user_converted`, is 1 if a user has a purchase in the sampled data and 0 otherwise.

## Dataset

[eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) on Kaggle, October and November 2019.

| | |
|---|---|
| Sample | 200,000 events: 100,000 chosen at random from each month |
| Raw columns | 9, including event type, product, category, brand, price, user and session |
| After cleaning | 199,183 rows |
| Positive class | 1.75% |

| Event | Count | Share |
|---|---:|---:|
| View | 190,035 | 95.0% |
| Cart | 6,812 | 3.4% |
| Purchase | 3,153 | 1.6% |

Activity peaks at around 16:00 UTC.

![Number of events by hour of day](images/hourly_activity.png)

The dataset is not included in this repository.

## Class imbalance

With 1.75% positives, a model that always predicts "no purchase" is over 98% accurate and finds no buyers. The project therefore uses ROC-AUC, Brier score, precision, recall and F1, and gives the rare class more weight during training.

## Feature engineering

| Group | Features |
|---|---|
| Time | hour, day, weekday, weekend flag |
| Session | event count, unique products, duration |
| User | total events, sessions, unique products, average viewed price |
| Funnel | views and carts per session, view-to-cart rate, cart-to-purchase rate |
| Other | unique categories, log price, log session duration |

## Models

| Model | Main parameters | Imbalance handling |
|---|---|---|
| Logistic Regression | `max_iter=1000` | `class_weight="balanced"` |
| Random Forest | 200 trees, `max_depth=10` | `class_weight="balanced"` |
| XGBoost | 500 trees, `max_depth=7`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.85` | `scale_pos_weight` |
| LightGBM | 500 trees, `max_depth=8`, `learning_rate=0.03` | `class_weight="balanced"` |
| Neural Network (Keras) | layers of 128 and 64, batch normalisation, dropout of 0.4 and 0.3 | class weights |

All models use a stratified 80/20 train/test split with random seed 42.

## Results

### Final models

Notebook 06, test split of 39,837 rows. Lower is better for the Brier score.

| Model | ROC-AUC | Brier score |
|---|---:|---:|
| **LightGBM (selected)** | **0.9984** | 0.00210 |
| XGBoost | 0.9980 | **0.00187** |
| Neural Network | 0.5000 | not measured |

XGBoost at a threshold of 0.786, chosen for the best F1 on the same test split:

| Class | Precision | Recall | F1 | Rows |
|---|---:|---:|---:|---:|
| No purchase | 1.00 | 1.00 | 1.00 | 39,138 |
| Purchase | 0.99 | 0.93 | 0.96 | 699 |

### Baselines

Notebook 04, using 12 features and an earlier version of the data (39,911 test rows).

| Model | ROC-AUC |
|---|---:|
| XGBoost (300 trees, `max_depth=6`, `learning_rate=0.05`) | 0.660 |
| Random Forest | 0.651 |
| Logistic Regression | 0.596 |

### Calibration

![Calibration curves for XGBoost and LightGBM on the test split](images/calibration_curves.png)

Both models are accurate at the extremes, where most predictions fall, but over-predict in the middle range.

### Model selection

LightGBM was selected for the highest ROC-AUC. The margin over XGBoost is very small, and XGBoost has the better Brier score, so either is a reasonable choice.

## Limitations

- **Target leakage.** `event_type`, `cart_to_purchase_rate`, and several user and session totals include the purchase being predicted. This explains most of the rise from 0.66 in the baselines to 0.998. The scores show how well the models recognise purchases already in the data, not how well they forecast new ones.
- **Sampling.** Random events rarely capture a user's full history (about 1.1 events per user), so some buyers are labelled as non-buyers.
- **Threshold.** It was chosen on the test split, so the precision, recall and F1 above are optimistic. The saved `optimal_threshold.pkl` comes from notebook 05, where a scaling mismatch makes the results invalid. Do not use it.
- **Neural network.** Its 0.50 was caused by missing values in the input, not by the model type.
- **Not production-ready.** The saved models are for study, not for live predictions.

**Next steps:** use only behaviour from before a prediction date, keep complete user histories, split by time, and choose the threshold on separate validation data.

## Repository structure

```text
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_cleaning_and_feature_engineering.ipynb
│   ├── 04_model_training_and_evaluation.ipynb
│   ├── 05_model_diagnostics_and_error_analysis.ipynb
│   └── 06_model_selection_and_finalization.ipynb
├── models/
│   ├── conversion_lgbm_model.joblib    # final LightGBM model
│   ├── xgboost_conversion_model.pkl    # baseline XGBoost (notebook 04)
│   ├── scaler.pkl                      # scaler from notebook 04
│   ├── scaler_notebook6.joblib         # scaler for the neural network
│   ├── feature_list.pkl                # features of the baseline XGBoost
│   └── optimal_threshold.pkl           # not valid, see Limitations
├── images/                             # charts from the notebooks
├── requirements.txt
└── LICENSE
```

## How to run

Requires **Python 3.12**.

```bash
git clone https://github.com/SATVIK-PANDEY-MITB/User_Conversion_Intelligence.git
cd User_Conversion_Intelligence
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
jupyter notebook
```

All results are saved in the notebooks, so you can read them without running anything.

To run them, download `2019-Oct.csv` and `2019-Nov.csv` from Kaggle into `data/raw/`. Notebooks 01 and 02 run in order. Notebook 03 stops with an error in a fresh run because its saved results came from cells run out of order, so the later notebooks need the original processed data. A note at the top of each notebook explains its known issues.

## License

The code is available under the [MIT License](LICENSE). The dataset is not covered and has its own terms on Kaggle.

## About me

I'm **Satvik Pandey**. I built this project to practise solving a business problem with machine learning, from raw data to model selection.

**Skills used here:** Python, pandas, scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, feature engineering, imbalanced classification and model evaluation.

GitHub: [@SATVIK-PANDEY-MITB](https://github.com/SATVIK-PANDEY-MITB)

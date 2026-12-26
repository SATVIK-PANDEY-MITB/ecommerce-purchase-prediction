# E-commerce Purchase Prediction

Predicting which e-commerce users will purchase in the next seven days, using imbalanced clickstream data.

This project compares five models and selects LightGBM. It reports two sets of results: my original ones, and the corrected ones after I investigated why the original score was so high.

## Results at a glance

| Model | Original ROC-AUC | Corrected ROC-AUC |
|---|---:|---:|
| **LightGBM (selected)** | 0.998 | **0.775** |
| XGBoost | 0.998 | 0.758 |
| Neural Network | 0.500 | 0.776 |
| Random Forest | 0.651 * | 0.780 |
| Logistic Regression | 0.596 * | 0.781 |

\* From an earlier notebook with fewer features.

- **Original:** a random split of 200,000 sampled events. These scores are affected by **target leakage**: the inputs included information about the purchase being predicted.
- **Corrected:** a later, unseen week, using only behaviour from before the prediction date. **These are the scores to expect on new data.**

The two columns use different data and a different task, so the gap is not a like-for-like drop. LightGBM is selected on average precision, which suits rare events better than ROC-AUC ([details](#model-selection)).

## Business problem and prediction objective

Few active users buy in any given week. Ranking them by purchase likelihood helps a marketing team decide who to contact when it cannot contact everyone.

> **At a cutoff date, given a user's previous 14 days of activity, will they purchase at least once in the next 7 days?**

The model scores every user with at least one event in those 14 days. It uses nothing from the cutoff onwards.

## Dataset

The data is [eCommerce behavior data from multi category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) on Kaggle. This project uses two of its monthly files.

| File | Events | Size |
|---|---:|---:|
| `2019-Oct.csv` | 42,448,764 | 5.7 GB |
| `2019-Nov.csv` | 67,501,979 | 9.0 GB |

Each row is one `view`, `cart` or `purchase` event with nine columns: `event_time`, `event_type`, `product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id` and `user_session`.

The original version used 200,000 randomly sampled events. The corrected version keeps the **complete history of 5% of users**, chosen by a hash of `user_id`: 266,311 users and 5,471,408 events after removing exact duplicates. The dataset is not included in this repository. Check its terms on Kaggle before you use it.

## Class imbalance

Only 2.7% of users in the corrected test set purchase. Predicting "no purchase" for everyone would be 97.3% accurate and useless, so accuracy is not used to compare models. Average precision, which focuses on the rare positive class, is the selection metric.

Logistic Regression, Random Forest, XGBoost and LightGBM are trained with class weights, so that errors on buyers count more. This inflates the raw probabilities, so the corrected version calibrates every model afterwards.

## Feature engineering

[`src/features.py`](src/features.py) builds 21 features per user for the corrected version. Training and inference call the same function.

| Group | Examples |
|---|---|
| Activity | views, carts, purchases, sessions, active days, views in the last 1 and 3 days |
| Breadth and focus | unique products and categories, views per session, repeat-view rate |
| Price | mean and maximum viewed price, total spend |
| Intent | products carted but not bought, size and carts of the latest session |
| Recency | hours since the last event, cart and purchase, and since the first event |

## Models compared

Both versions use the same hyperparameters, except for the neural network.

| Model | Main settings | Class imbalance |
|---|---|---|
| Logistic Regression | `max_iter=1000` | `class_weight="balanced"` |
| Random Forest | 200 trees, `max_depth=10` | `class_weight="balanced"` |
| XGBoost | 500 trees, `max_depth=7`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.85` | `scale_pos_weight` |
| LightGBM | 500 trees, `max_depth=8`, `learning_rate=0.03` | `class_weight="balanced"` |
| Neural Network | layers of 128 and 64, batch size 2,048, up to 30 epochs, early stopping | class weights in the original only |

For the corrected version, the neural network was rebuilt in scikit-learn. It keeps the original Keras layer sizes but not dropout, batch normalisation or class weights, which scikit-learn's version does not support. Random seeds are fixed at 42.

## Original results

These are the results of the original notebooks, kept in [`notebooks/legacy`](notebooks/legacy).

> **Affected by target leakage.** The boosting scores below are high because the inputs contained the purchase being predicted. They do not show how the models would perform on new users.

**Advanced models** (notebook 06, random 20% test split, 39,837 rows):

| Model | ROC-AUC | Brier score |
|---|---:|---:|
| LightGBM (selected) | 0.9984 | 0.00210 |
| XGBoost | 0.9980 | 0.00187 |
| Neural Network (Keras) | 0.5000 | not reported |

At a threshold of 0.786, XGBoost reached precision 0.99, recall 0.93 and F1 0.96.

**Baseline models** (notebook 04, an earlier version of the data, 39,911 rows):

| Model | ROC-AUC |
|---|---:|
| XGBoost | 0.660 |
| Random Forest | 0.651 |
| Logistic Regression | 0.596 |

This first XGBoost used 300 trees, `max_depth=6` and `learning_rate=0.05`. The baseline features also counted the purchase, so these scores are affected by leakage too.

Running notebook 06 again reproduces its ROC-AUC values. Notebook 04 could not be repeated because its version of the data no longer exists.

![Original calibration curves for XGBoost and LightGBM](images/calibration_curves.png)

*Original calibration curves from notebook 06, also affected by leakage.*

### Why the original score was so high

Correcting the problems one by one shows where the 0.998 came from:

![ROC-AUC of the original dataset as leakage is removed](reports/figures/leakage_audit.png)

- **The purchase was an input.** 89% of positive rows were the purchase event itself, and `cart_to_purchase_rate` was calculated from it.
- **Aggregates included the purchase.** Removing the two most obvious columns changed nothing, because user and session totals still counted it.
- **Labels were unreliable.** Sampling random events left about 1.1 events per user, so 37% of users labelled "not converted" had in fact purchased in the raw data. The sample was not representative of user behaviour.
- **The threshold was tuned on the test set.** The saved value of 0.0022 also labelled almost every user a buyer.
- **The neural network's 0.50 was a bug.** Missing values turned its weights into NaN. It was not evidence against neural networks.
- **LightGBM did not have the best calibration.** XGBoost had the lower Brier score (0.00187 against 0.00210).

## How the evaluation was corrected

| Split | Cutoff dates (2019) | Label window | Rows | Purchase rate |
|---|---|---|---:|---:|
| Train | 15, 22, 29 Oct | 15 Oct – 4 Nov | 266,245 | 3.3% |
| Validation | 8 Nov | 8 – 14 Nov | 93,866 | 2.9% |
| Test | 24 Nov | 24 – 30 Nov | 119,839 | 2.7% |

- Splits move forward in time and their label windows do not overlap.
- One half of the validation users is used for model selection and the threshold. The other half fits the probability calibrators.
- The test set is used only once those choices are fixed.
- Validation labels end on 14 November because the sampled data has no purchases on 15 November and an unusual spike on 16–17 November.
- A user can appear in several splits at different dates, as they would in real use. Results for users not seen in training are reported below.

## Corrected results

**Test set: 119,839 users, cutoff 24 November 2019.** Probabilities are calibrated. Lower is better for the Brier score.

| Model | ROC-AUC | Average precision (95% CI) | Brier | Buyers found in top 10% |
|---|---:|---:|---:|---:|
| **LightGBM (selected)** | 0.775 | 0.169 (0.159–0.184) | 0.0242 | 43.1% |
| XGBoost | 0.758 | 0.159 (0.147–0.173) | 0.0243 | 41.3% |
| Random Forest | 0.780 | 0.159 (0.148–0.171) | 0.0243 | 43.4% |
| Neural Network (MLP) | 0.776 | 0.161 (0.150–0.176) | 0.0244 | 44.0% |
| Logistic Regression | 0.781 | 0.155 (0.145–0.169) | 0.0252 | 44.7% |
| Rule: past purchases, then carts, then views | 0.769 | 0.136 | n/a | n/a |
| No skill | 0.500 | 0.027 | n/a | n/a |

In the 10% of users LightGBM ranks highest, 11.5% purchase, about 4.3 times the average rate.

![Precision-recall curve for LightGBM on the test set](reports/figures/precision_recall.png)

### Calibration and threshold

Each model's probabilities are adjusted with Platt scaling. For LightGBM this reduces the expected calibration error on the test set from 0.349 to 0.004. It still **over-predicts for the highest-scoring users**: the top tenth averages a 13.9% predicted rate and an 11.5% actual rate.

![Calibration plot for LightGBM on the test set](reports/figures/calibration.png)

The threshold of 0.128 maximises F1 on validation data. On the test set:

| | Predicted: no purchase | Predicted: purchase |
|---|---:|---:|
| **Actual: no purchase** | 113,204 | 3,426 |
| **Actual: purchase** | 2,394 | 815 |

This gives precision 0.192, recall 0.254 and F1 0.219. Maximum F1 is only a default. A real campaign should set the threshold from its contact cost and the value of a conversion.

### Model selection

LightGBM was selected because it had the highest average precision on validation: 0.205, against 0.200 for the neural network, 0.193 for Random Forest and 0.190 for XGBoost and Logistic Regression.

The test set supports that choice. LightGBM has the highest average precision and the lowest Brier score, and in paired bootstrap comparisons its lead in average precision over each other model excludes zero. It is not best on everything: Logistic Regression has a slightly higher ROC-AUC (0.781) and finds slightly more buyers in the top 10%, so it is a strong and simpler alternative. The simple rule is also close on ROC-AUC, but clearly behind on average precision.

### Where it works less well

| Test users | Users | Purchase rate | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|
| Purchased in the last 14 days | 14,047 | 10.5% | 0.681 | 0.293 |
| No purchase in the last 14 days | 105,792 | 1.6% | 0.697 | 0.045 |
| Not in any training snapshot | 72,152 | 1.8% | 0.787 | 0.151 |

Much of the overall performance comes from separating recent buyers from everyone else.

## Repository structure

```text
├── src/
│   ├── config.py            # paths, dates and other settings
│   ├── data.py              # samples complete user histories from the raw files
│   ├── features.py          # features and labels at a cutoff date
│   ├── train.py             # training, selection, calibration, evaluation
│   ├── predict.py           # scores users with the saved model
│   ├── plots.py             # README figures
│   └── audit_legacy.py      # leakage audit of the original dataset
├── notebooks/
│   ├── leakage_audit_and_evaluation.ipynb   # start here
│   └── legacy/              # original notebooks, archived
├── models/
│   ├── conversion_model.joblib              # current model, calibrator and threshold
│   └── legacy/              # original artifacts; do not use for predictions
├── reports/                 # corrected metrics (JSON) and figures
├── images/                  # charts from the original notebooks
├── examples/sample_events.csv               # small synthetic input
├── tests/
├── requirements.txt
├── requirements-dev.txt     # adds tests and notebooks
└── LICENSE
```

## Installation

Requires **Python 3.12**.

```bash
git clone https://github.com/SATVIK-PANDEY-MITB/ecommerce-purchase-prediction.git
cd ecommerce-purchase-prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements-dev.txt
```

## How to run

**Without the dataset**, you can run the tests, score the example, and open the results notebook:

```bash
python -m pytest
python -m src.predict --events examples/sample_events.csv --cutoff 2019-11-24
jupyter execute notebooks/leakage_audit_and_evaluation.ipynb
```

**To reproduce the results**, download the two files from Kaggle into `data/raw/`, then run:

```bash
python -m src.data      # sample users from both months
python -m src.train     # train, select, calibrate, evaluate
python -m src.plots     # redraw the figures
```

This overwrites the saved model and `reports/`. To keep the data elsewhere, set the `UCI_DATA_DIR` environment variable to a folder that contains `raw/`.

`python -m src.audit_legacy` repeats the leakage audit. It needs the original `ml_ready_user_events.csv` in `data/processed/`, which is not included and cannot be regenerated exactly because the original notebooks were run out of order.

## Using the saved model

```python
from src.predict import read_events, score_users

events = read_events("examples/sample_events.csv")
scores = score_users(events, cutoff="2019-11-24")
```

`score_users` returns a `purchase_probability` and a `predicted_buyer` flag for each user. The input needs the raw dataset's columns (`category_code` and `brand` are optional) and at least 14 days of events before the cutoff. The example file is synthetic and only shows the format.

The model file uses `joblib`, which can run code when loaded. Load only files you trust, with the package versions in `requirements.txt`.

## Limitations and future work

- **One test week.** The bootstrap intervals cover variation between users, not between weeks. The test week includes Black Friday. Testing several weeks across more months is the most important next step.
- **Changing data collection.** Cart events rise sharply from 8 November, after the training period, which affects cart features.
- **Limited history.** 14 days of activity cannot separate new customers from lapsed ones.
- **Little tuning.** Models keep their original settings. In an earlier run, more regularised boosting settings with early stopping and no class weights scored about 0.79 ROC-AUC and 0.18 average precision on the same test week, so tuning on validation data is worthwhile.
- **Likelihood, not impact.** The model finds likely buyers, not people who buy *because* they were contacted. That needs an experiment.
- **Not production-ready.** It has only been evaluated offline on 2019 data from one store.

## License

The code is released under the [MIT License](LICENSE). The licence does not cover the dataset, which belongs to its original publisher and has its own terms on Kaggle.

## About me

I'm **Satvik Pandey**. I'm interested in machine learning that holds up outside a notebook. This project takes a business problem from raw data to a usable model, and the most valuable lesson was learning to question a result that looked too good.

| Area | In this project |
|---|---|
| Data processing | pandas, PyArrow, 110 million clickstream events |
| Machine learning | scikit-learn, LightGBM, XGBoost, TensorFlow/Keras |
| Evaluation | time-based validation, calibration, threshold selection, leakage detection |
| Engineering | Python modules, pytest, reproducible results |

Find more of my work on GitHub: [@SATVIK-PANDEY-MITB](https://github.com/SATVIK-PANDEY-MITB)

"""Train, select, calibrate and evaluate the conversion models.

    python -m src.train

Order of operations (the test snapshot is only touched in the last step):
  1. fit every candidate on the training cutoffs
  2. validation half A: model selection (average precision)
  3. validation half B: fit the probability calibrator of each model
  4. validation half A: choose the decision threshold on calibrated scores
  5. test snapshot: evaluate everything once
"""

import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    HORIZON_DAYS, LOOKBACK_DAYS, MODEL_DIR, PROCESSED_DIR, REPORTS_DIR, SEED,
    TEST_CUTOFF, TRAIN_CUTOFFS, USER_FRACTION, VALID_CUTOFF,
)
from src.data import load_events
from src.features import FEATURES, build_snapshot


def fit_candidates(X, y):
    """Fit all models with the hyperparameters of the original notebooks (04 and 06).

    Class weighting inflates the raw probabilities; the calibrators correct that.
    """
    def scaled(model):
        return make_pipeline(
            FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler(), model
        )

    models = {
        "Logistic Regression": scaled(LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=SEED, n_jobs=8,
        ),
        # The original Keras layer sizes, batch size, epochs and patience. Dropout,
        # batch normalisation and class weights are not available in scikit-learn.
        "Neural Network (MLP)": scaled(MLPClassifier(
            (128, 64), batch_size=2048, max_iter=30, early_stopping=True,
            validation_fraction=0.2, n_iter_no_change=5, random_state=SEED,
        )),
        "XGBoost": XGBClassifier(
            n_estimators=500, max_depth=7, learning_rate=0.03, subsample=0.85,
            colsample_bytree=0.85, scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
            eval_metric="auc", random_state=SEED, n_jobs=8,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500, max_depth=8, learning_rate=0.03, class_weight="balanced",
            random_state=SEED, n_jobs=8, verbose=-1,
        ),
    }
    return {name: model.fit(X, y) for name, model in models.items()}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predict_raw(model, X):
    return model.predict_proba(X[FEATURES])[:, 1]


def predict_calibrated(model, calibrator, X):
    return calibrator.predict_proba(logit(predict_raw(model, X)))[:, 1]


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def calibration_error(y, p, bins=10):
    """Expected calibration error over equal-count bins."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": p})
    grouped = frame.groupby(pd.qcut(frame["p"].rank(method="first"), bins, labels=False))
    return float(((grouped["y"].mean() - grouped["p"].mean()).abs() * grouped.size()).sum() / len(frame))


def ranking_metrics(y, p):
    y = np.asarray(y)
    top = np.argsort(-p, kind="stable")[: len(p) // 10]
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": calibration_error(y, p),
        "mean_predicted": float(np.mean(p)),
        "precision_top_10pct": float(y[top].mean()),
        "recall_top_10pct": float(y[top].sum() / y.sum()),
    }


def threshold_metrics(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y, pred)), "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)), "accuracy": float((tp + tn) / len(y)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap(y, scores, best, n=200):
    """95% intervals over test users, plus paired differences to the best model."""
    rng, y = np.random.default_rng(SEED), np.asarray(y)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(n)]

    def evaluate(p, i):
        return roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])

    draws = {}
    for name, p in scores.items():
        jobs = (joblib.delayed(evaluate)(p, i) for i in samples)
        draws[name] = np.array(joblib.Parallel(n_jobs=6, prefer="threads")(jobs))

    def interval(a):
        return [float(v) for v in np.percentile(a, [2.5, 97.5])]

    return {name: {
        "roc_auc_ci": interval(d[:, 0]), "average_precision_ci": interval(d[:, 1]),
        "ap_minus_selected_ci": interval(d[:, 1] - draws[best][:, 1]),
    } for name, d in draws.items()}


def main():
    events = load_events()
    train = [build_snapshot(events, c) for c in TRAIN_CUTOFFS]
    X_train = pd.concat([x for x, _ in train])
    y_train = pd.concat([y for _, y in train])
    X_valid, y_valid = build_snapshot(events, VALID_CUTOFF)
    X_test, y_test = build_snapshot(events, TEST_CUTOFF)
    half_a = np.random.default_rng(SEED).random(len(X_valid)) < 0.5
    Xa, ya, Xb, yb = X_valid[half_a], y_valid[half_a], X_valid[~half_a], y_valid[~half_a]

    models = fit_candidates(X_train, y_train)
    calibrators, validation = {}, {}
    for name, model in models.items():
        calibrators[name] = LogisticRegression(C=1e6).fit(logit(predict_raw(model, Xb)), yb)
        validation[name] = ranking_metrics(ya, predict_calibrated(model, calibrators[name], Xa))
    best = max(validation, key=lambda n: validation[n]["average_precision"])
    thresholds = {
        n: best_f1_threshold(ya, predict_calibrated(m, calibrators[n], Xa)) for n, m in models.items()
    }

    # ---- test snapshot: used from here on only ----
    scores = {n: predict_calibrated(m, calibrators[n], X_test) for n, m in models.items()}
    intervals = bootstrap(y_test, scores, best)
    test = {n: {
        **ranking_metrics(y_test, p), **intervals[n],
        "uncalibrated_brier": float(brier_score_loss(y_test, predict_raw(models[n], X_test))),
        "uncalibrated_ece": calibration_error(y_test, predict_raw(models[n], X_test)),
        "at_threshold": threshold_metrics(y_test, p, thresholds[n]),
    } for n, p in scores.items()}
    heuristic = X_test["purchases"] * 1000 + X_test["carts"] * 10 + X_test["views"] / 1000
    test["Rule: past purchases, then carts, then views"] = {
        "roc_auc": float(roc_auc_score(y_test, heuristic)),
        "average_precision": float(average_precision_score(y_test, heuristic)),
    }

    final = scores[best]
    seen = X_test.index.isin(X_train.index)
    bought = (X_test["purchases"] > 0).to_numpy()
    segments = {}
    for name, mask in {
        "User not in any training snapshot": ~seen, "User in a training snapshot": seen,
        "No purchase in lookback window": ~bought, "Purchase in lookback window": bought,
    }.items():
        y_seg = y_test[mask]
        segments[name] = {
            "users": int(mask.sum()), "positive_rate": float(y_seg.mean()),
            "roc_auc": float(roc_auc_score(y_seg, final[mask])),
            "average_precision": float(average_precision_score(y_seg, final[mask])),
        }

    def describe(X, y):
        return {"rows": len(X), "users": int(X.index.nunique()), "positives": int(y.sum()),
                "positive_rate": float(y.mean())}

    metrics = {
        "task": {"lookback_days": LOOKBACK_DAYS, "horizon_days": HORIZON_DAYS,
                 "user_fraction": USER_FRACTION, "train_cutoffs": TRAIN_CUTOFFS,
                 "valid_cutoff": VALID_CUTOFF, "test_cutoff": TEST_CUTOFF},
        "data": {"train": describe(X_train, y_train), "validation": describe(X_valid, y_valid),
                 "test": describe(X_test, y_test)},
        "selected_model": best, "validation": validation, "test": test, "test_segments": segments,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({
        "model_name": best, "model": models[best], "calibrator": calibrators[best],
        "threshold": thresholds[best], "features": FEATURES, "task": metrics["task"],
    }, MODEL_DIR / "conversion_model.joblib", compress=3)
    pd.DataFrame({"converted": y_test, **scores}).to_parquet(PROCESSED_DIR / "test_predictions.parquet")

    print(json.dumps(metrics["data"], indent=2))
    print("selected on validation:", best)
    print(pd.DataFrame(validation).T.round(4).to_string())
    print(pd.DataFrame(test).T.drop(columns="at_threshold").to_string())
    print(pd.DataFrame({n: t["at_threshold"] for n, t in test.items() if "at_threshold" in t}).T.round(4).to_string())
    print(pd.DataFrame(segments).T.round(4).to_string())


if __name__ == "__main__":
    main()

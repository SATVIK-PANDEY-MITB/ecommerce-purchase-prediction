import numpy as np
import pandas as pd
import pytest

from src.config import (
    HORIZON_DAYS, LOOKBACK_DAYS, MODEL_DIR, ROOT, TEST_CUTOFF, TRAIN_CUTOFFS, VALID_CUTOFF,
)
from src.data import in_sample
from src.features import FEATURES, build_features, build_labels
from src.predict import read_events, score_users

CUTOFF = "2019-11-24"


@pytest.fixture
def events():
    return read_events(ROOT / "examples" / "sample_events.csv")


def test_features_ignore_everything_from_the_cutoff_onwards(events):
    past = events[events["event_time"] < CUTOFF]
    assert len(past) < len(events)
    pd.testing.assert_frame_equal(build_features(events, CUTOFF), build_features(past, CUTOFF))


def test_event_exactly_at_cutoff_is_label_not_feature(events):
    at_cutoff = events.iloc[[0]].assign(event_time=pd.Timestamp(CUTOFF), event_type="purchase")
    extended = pd.concat([events, at_cutoff])
    assert build_features(extended, CUTOFF).loc[1, "purchases"] == 0
    assert build_labels(extended, CUTOFF, [1]).loc[1] == 1


def test_labels_use_only_the_horizon(events):
    labels = build_labels(events, CUTOFF, [1, 2, 3])
    assert labels.to_dict() == {1: 0, 2: 1, 3: 0}  # user 3 bought before the cutoff
    late = events.assign(event_time=events["event_time"] + pd.Timedelta(days=HORIZON_DAYS + 5))
    assert build_labels(late[late["user_id"] == 2], CUTOFF, [2]).loc[2] == 0


def test_feature_values(events):
    X = build_features(events, CUTOFF)
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()
    assert X.loc[1, ["views", "carts", "purchases", "carted_not_purchased"]].tolist() == [2, 1, 0, 1]
    assert X.loc[3, ["purchases", "spend", "carted_not_purchased"]].tolist() == [1, 250, 0]
    assert X.loc[1, "last_session_events"] == 2
    assert X.loc[3, "hours_since_last_event"] == 4


def test_label_windows_do_not_overlap_between_splits():
    horizon = pd.Timedelta(days=HORIZON_DAYS)
    assert pd.Timestamp(max(TRAIN_CUTOFFS)) + horizon <= pd.Timestamp(VALID_CUTOFF)
    assert pd.Timestamp(VALID_CUTOFF) + horizon <= pd.Timestamp(TEST_CUTOFF)
    assert pd.Timestamp(min(TRAIN_CUTOFFS)) - pd.Timedelta(days=LOOKBACK_DAYS) >= pd.Timestamp("2019-10-01")


def test_user_sampling_is_deterministic_and_close_to_the_fraction():
    users = np.arange(500_000_000, 500_200_000)
    assert (in_sample(users) == in_sample(users)).all()
    assert in_sample(users, 0.05).mean() == pytest.approx(0.05, abs=0.005)


@pytest.mark.skipif(not (MODEL_DIR / "conversion_model.joblib").exists(), reason="model not trained")
def test_saved_model_scores_users(events):
    result = score_users(events, CUTOFF)
    assert set(result.index) == {1, 2, 3}
    assert result["purchase_probability"].between(0, 1).all()
    assert result.loc[3, "purchase_probability"] > result.loc[2, "purchase_probability"]


def test_missing_columns_are_reported(events):
    with pytest.raises(ValueError, match="price"):
        score_users(events.drop(columns="price"), CUTOFF)

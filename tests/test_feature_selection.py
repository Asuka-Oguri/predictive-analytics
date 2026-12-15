import numpy as np
import pandas as pd
import pytest

from energy_forecasting.feature_selection.filters import (
    compute_base_fs_scores,
    mrmr_regression_scores,
    rrelieff_regression_scores,
)

from energy_forecasting.feature_selection.ensemble_filter import (
    select_ensemble_features,
)


def test_mrmr_returns_one_rank_per_feature():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(50, 3))

    y = (
        2.0 * X[:, 0]
        - X[:, 1]
        + rng.normal(scale=0.1, size=50)
    )

    ranks = mrmr_regression_scores(
        X,
        y,
        random_state=42,
        max_rows=50
    )

    assert ranks.shape == (3,)
    assert sorted(ranks.tolist()) == [1.0, 2.0, 3.0]


def test_rrelieff_small_sample_returns_zero_scores():
    X = np.array([
        [0.0, 1.0],
        [1.0, 0.0]
    ])

    y = np.array([0.0, 1.0])

    scores = rrelieff_regression_scores(
        X,
        y,
        n_updates=10,
        random_state=42
    )

    assert scores.shape == (2,)
    np.testing.assert_array_equal(scores, np.zeros(2))


def test_compute_base_fs_scores_returns_expected_columns():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(60, 3))

    y = (
        2.0 * X[:, 0]
        - X[:, 1]
        + rng.normal(scale=0.1, size=60)
    )

    feature_names = [
        "feature_a",
        "feature_b",
        "feature_c"
    ]

    scores, model = compute_base_fs_scores(
        X,
        y,
        feature_names,
        experiment_mode="quick",
        rrelieff_updates=20,
        random_state=42
    )

    assert scores.index.tolist() == feature_names

    assert scores.columns.tolist() == [
        "mRMR",
        "Random Forest",
        "Relief",
        "F-test FS"
    ]

    assert np.isfinite(scores.to_numpy()).all()

    assert (scores.to_numpy() >= 0.0).all()
    assert (scores.to_numpy() <= 1.0).all()

    assert hasattr(model, "feature_importances_")
    assert model.n_features_in_ == 3


def test_ensemble_filter_selects_expected_features():
    score_df = pd.DataFrame(
        {
            "mRMR": [1.0, 0.9, 0.8, 0.2, 0.1],
            "Random Forest": [1.0, 0.9, 0.1, 0.8, 0.2],
            "Relief": [1.0, 0.1, 0.9, 0.8, 0.2],
            "F-test FS": [1.0, 0.1, 0.9, 0.8, 0.2],
        },
        index=["f1", "f2", "f3", "f4", "f5"]
    )

    result = select_ensemble_features(
        score_df,
        n_filter_features=3,
        min_votes=2
    )

    assert result["selected_features"] == ["f1", "f3", "f4"]

    assert result["vote_counts"].to_dict() == {
        "f1": 4,
        "f2": 2,
        "f3": 3,
        "f4": 3,
        "f5": 0
    }

    assert result["underfilled"] is False
    assert result["ensemble_table"]["selected_S1"].sum() == 3
    assert len(result["sensitivity"]) == 5


def test_ensemble_filter_rejects_missing_method_columns():
    incomplete = pd.DataFrame(
        {"mRMR": [0.5]},
        index=["f1"]
    )

    with pytest.raises(
        ValueError,
        match="Missing feature selection scores"
    ):
        select_ensemble_features(incomplete)
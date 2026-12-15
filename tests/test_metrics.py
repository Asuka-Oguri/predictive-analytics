import math
import pytest

from energy_forecasting.evaluation.metrics import regression_metrics


def test_regression_metrics_known_values():
    result = regression_metrics(
        [1.0, 2.0, 0.0],
        [2.0, 2.0, 0.0]
    )

    assert math.isclose(result["RMSE"], math.sqrt(1 / 3))
    assert math.isclose(result["MAE"], 1 / 3)

    assert math.isclose(
        result["MAPE_pct_excluding_zero"],
        50.0
    )

    assert result["MAPE_excluded_zero_count"] == 1

    assert math.isclose(result["R2"], 0.5)

    assert math.isclose(
        result["sMAPE_pct_supplement"],
        100 / 3
    )

    assert math.isclose(
        result["rRMSE_article_literal"],
        math.sqrt(1 / 24)
    )


def test_regression_metrics_reject_length_mismatch():
    with pytest.raises(ValueError, match="Length mismatch"):
        regression_metrics([1.0, 2.0], [1.0])


def test_r2_is_nan_for_single_observation():
    result = regression_metrics([3.0], [2.0])

    assert math.isnan(result["R2"])
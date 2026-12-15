
"""
Evaluation utilities for Energy Forecasting.

Metrics are kept consistent with the original ABC notebook.
"""

import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def regression_metrics(y_true, y_pred):
    """
    Calculate regression metrics in original target units.

    Maintains the formulas from notebook cell 49.
    """

    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()

    if len(yt) != len(yp):
        raise ValueError(
            f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}"
        )

    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))

    nonzero = np.abs(yt) > 1e-12

    mape_pct = (
        float(
            np.mean(
                np.abs(
                    (yt[nonzero] - yp[nonzero])
                    / yt[nonzero]
                )
            ) * 100
        )
        if nonzero.any()
        else np.nan
    )

    r2 = (
        float(r2_score(yt, yp))
        if len(yt) > 1
        else np.nan
    )

    denom = float(np.sum(yp ** 2))

    rrmse_article_literal = (
        float(
            np.sqrt(
                mean_squared_error(yt, yp) / denom
            )
        )
        if denom > 0
        else np.nan
    )

    nrmse_mean_pct = float(
        rmse / max(abs(np.mean(yt)), 1e-12) * 100
    )

    smape_denom = np.abs(yt) + np.abs(yp)
    smape_valid = smape_denom > 1e-12

    smape_pct = (
        float(
            np.mean(
                2 * np.abs(
                    yt[smape_valid] - yp[smape_valid]
                ) / smape_denom[smape_valid]
            ) * 100
        )
        if smape_valid.any()
        else np.nan
    )

    return {
        "RMSE": rmse,
        "rRMSE_article_literal": rrmse_article_literal,
        "NRMSE_mean_pct_supplement": nrmse_mean_pct,
        "MAPE_pct_excluding_zero": mape_pct,
        "MAPE_excluded_zero_count": int((~nonzero).sum()),
        "sMAPE_pct_supplement": smape_pct,
        "MAE": mae,
        "R2": r2,
    }

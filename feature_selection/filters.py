
"""
Filter-based Feature Selection methods.

Algorithms are adapted directly from the original
ABC notebook cell 24.

Methods:
1. mRMR
2. Random Forest
3. RReliefF
4. F-test
"""

import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    mutual_info_regression,
    f_regression,
)

from sklearn.ensemble import RandomForestRegressor

from sklearn.neighbors import NearestNeighbors


def _minmax_relative_importance(
    scores,
    feature_names,
    rank_only=False
):

    values = pd.Series(
        np.asarray(scores, dtype=float),
        index=list(feature_names)
    )

    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    fill_value = (
        values.min()
        if values.notna().any()
        else 0.0
    )

    values = values.fillna(fill_value)

    if rank_only:

        ranks = values.rank(
            method="average",
            ascending=True
        )

        if len(values) <= 1:
            return pd.Series(1.0, index=values.index)

        return (
            (ranks - 1) / (len(values) - 1)
        ).sort_values(ascending=False)

    low = float(values.min())
    high = float(values.max())

    if np.isclose(high, low):

        ranks = values.rank(
            method="average",
            ascending=True
        )

        normalized = (
            ranks - 1
        ) / max(len(values) - 1, 1)

    else:

        normalized = (
            (values - low) / (high - low)
        )

    return normalized.sort_values(ascending=False)


def mrmr_regression_scores(
    X,
    y,
    random_state=42,
    max_rows=5000
):

    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float)

    n, p = Xv.shape

    rng = np.random.default_rng(random_state)

    if n > max_rows:

        idx = np.sort(
            rng.choice(
                n,
                size=max_rows,
                replace=False
            )
        )

        Xv = Xv[idx]
        yv = yv[idx]

    relevance = mutual_info_regression(
        Xv,
        yv,
        random_state=random_state
    )

    redundancy = np.zeros((p, p), dtype=float)

    for i in range(p):

        for j in range(i + 1, p):

            mi_ij = mutual_info_regression(
                Xv[:, [i]],
                Xv[:, j],
                random_state=random_state
            )[0]

            redundancy[i, j] = mi_ij
            redundancy[j, i] = mi_ij

    selected = []
    remaining = set(range(p))

    while remaining:

        best_idx = None
        best_score = -np.inf

        for j in remaining:

            if not selected:

                score = relevance[j]

            else:

                score = (
                    relevance[j]
                    - redundancy[j, selected].mean()
                )

            if score > best_score:

                best_idx = j
                best_score = score

        selected.append(best_idx)
        remaining.remove(best_idx)

    ranks = np.empty(p, dtype=float)

    for rank, idx in enumerate(selected, start=1):
        ranks[idx] = p - rank + 1

    return ranks


def rrelieff_regression_scores(
    X,
    y,
    n_updates=1200,
    k=10,
    sigma=50.0,
    random_state=42
):

    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float).ravel()

    n, p = Xv.shape

    if n < 3:
        return np.zeros(p)

    k = min(k, n - 1)

    rng = np.random.default_rng(random_state)

    query_n = min(n_updates, n)

    query_idx = rng.choice(
        n,
        size=query_n,
        replace=False
    )

    nn = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        n_jobs=-1
    )

    nn.fit(Xv)

    distances, neighbors = nn.kneighbors(
        Xv[query_idx],
        return_distance=True
    )

    y_range = max(
        float(np.nanmax(yv) - np.nanmin(yv)),
        1e-12
    )

    x_ranges = np.maximum(
        np.nanmax(Xv, axis=0) - np.nanmin(Xv, axis=0),
        1e-12
    )

    Wdy = 0.0
    Wdj = np.zeros(p)
    Wdydj = np.zeros(p)

    effective_updates = 0

    for row, source_idx in enumerate(query_idx):

        valid = neighbors[row] != source_idx

        neigh_idx = neighbors[row][valid][:k]

        if len(neigh_idx) == 0:
            continue

        ranks = np.arange(
            1,
            len(neigh_idx) + 1,
            dtype=float
        )

        weights = np.exp(
            -((ranks / sigma) ** 2)
        )

        weights /= max(weights.sum(), 1e-12)

        dy = (
            np.abs(yv[source_idx] - yv[neigh_idx])
            / y_range
        )

        dx = (
            np.abs(Xv[source_idx] - Xv[neigh_idx])
            / x_ranges
        )

        Wdy += float(np.sum(weights * dy))

        Wdj += np.sum(
            weights[:, None] * dx,
            axis=0
        )

        Wdydj += np.sum(
            weights[:, None] * dx * dy[:, None],
            axis=0
        )

        effective_updates += 1

    if effective_updates == 0:
        return np.zeros(p)

    Wdy /= effective_updates
    Wdj /= effective_updates
    Wdydj /= effective_updates

    first = Wdydj / max(Wdy, 1e-12)

    second = (
        Wdj - Wdydj
    ) / max(1.0 - Wdy, 1e-12)

    return np.nan_to_num(
        first - second,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


def compute_base_fs_scores(
    X,
    y,
    feature_names,
    experiment_mode="paper",
    rrelieff_updates=4000,
    random_state=42
):

    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float)

    rng = np.random.default_rng(random_state)

    # 1. mRMR
    mrmr_raw = mrmr_regression_scores(
        Xv,
        yv,
        random_state=random_state
    )

    # 2. Random Forest
    rf_n = min(
        len(Xv),
        10000 if experiment_mode == "quick" else 16000
    )

    rf_idx = (
        np.sort(
            rng.choice(
                len(Xv),
                size=rf_n,
                replace=False
            )
        )
        if len(Xv) > rf_n
        else np.arange(len(Xv))
    )

    rf = RandomForestRegressor(
        n_estimators=250,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )

    rf.fit(
        Xv[rf_idx],
        yv[rf_idx]
    )

    # 3. RReliefF
    relief_raw = rrelieff_regression_scores(
        Xv,
        yv,
        n_updates=rrelieff_updates,
        k=10,
        sigma=50.0,
        random_state=random_state
    )

    # 4. F-test
    f_raw, _ = f_regression(Xv, yv)

    finite_f = f_raw[np.isfinite(f_raw)]

    f_fill = (
        float(finite_f.max())
        if len(finite_f)
        else 0.0
    )

    f_raw = np.nan_to_num(
        f_raw,
        nan=0.0,
        posinf=f_fill,
        neginf=0.0
    )

    # 5. Normalize importance scores
    score_df = pd.DataFrame(
        index=list(feature_names)
    )

    score_df["mRMR"] = _minmax_relative_importance(
        mrmr_raw,
        feature_names,
        rank_only=True
    )

    score_df["Random Forest"] = _minmax_relative_importance(
        rf.feature_importances_,
        feature_names
    )

    score_df["Relief"] = _minmax_relative_importance(
        relief_raw,
        feature_names
    )

    score_df["F-test FS"] = _minmax_relative_importance(
        f_raw,
        feature_names
    )

    return score_df, rf

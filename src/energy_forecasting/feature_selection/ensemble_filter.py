
"""
Ensemble Filter Feature Selection.

Implements:
- Top-m voting
- Average relative importance
- Minimum vote threshold
- Final S1 feature subset
"""

import pandas as pd


BASE_METHODS = [
    "mRMR",
    "Random Forest",
    "Relief",
    "F-test FS",
]


def select_ensemble_features(
    score_df,
    n_filter_features=10,
    min_votes=2
):

    missing_methods = [
        method
        for method in BASE_METHODS
        if method not in score_df.columns
    ]

    if missing_methods:

        raise ValueError(
            f"Missing feature selection scores: {missing_methods}"
        )

    feature_names = score_df.index.tolist()

    m = min(
        n_filter_features,
        len(feature_names)
    )

    vote_counts = pd.Series(
        0,
        index=feature_names,
        dtype=int
    )

    base_method_top_features = {}

    # --------------------------------------------------------
    # Voting
    # --------------------------------------------------------

    for method in BASE_METHODS:

        top_method = (
            score_df[method]
            .nlargest(m)
            .index.tolist()
        )

        base_method_top_features[method] = top_method

        vote_counts.loc[top_method] += 1

    # --------------------------------------------------------
    # Average importance
    # --------------------------------------------------------

    ensemble_table = score_df.copy()

    ensemble_table["Vote"] = vote_counts

    ensemble_table["Average importance"] = (
        ensemble_table[BASE_METHODS].mean(axis=1)
    )

    ensemble_table["vote_threshold_met"] = (
        ensemble_table["Vote"] >= min_votes
    )

    ensemble_table["Final rank"] = (
        ensemble_table["Average importance"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # --------------------------------------------------------
    # Select final S1
    # --------------------------------------------------------

    eligible = ensemble_table[
        ensemble_table["vote_threshold_met"]
    ].copy()

    eligible = eligible.sort_values(
        ["Average importance", "Vote"],
        ascending=[False, False]
    )

    selected_features = (
        eligible.head(m).index.tolist()
    )

    if not selected_features:

        raise RuntimeError(
            "Ensemble Filter selected no features."
        )

    underfilled = len(selected_features) < m

    ensemble_table["selected_S1"] = (
        ensemble_table.index.isin(selected_features)
    )

    ensemble_table = ensemble_table.sort_values(
        ["selected_S1", "Average importance", "Vote"],
        ascending=[False, False, False]
    )

    # --------------------------------------------------------
    # Sensitivity analysis for m
    # --------------------------------------------------------

    sensitivity_rows = []

    for m_test in [5, 8, 10, 12, 15]:

        mt = min(
            m_test,
            len(feature_names)
        )

        votes_mt = pd.Series(
            0,
            index=feature_names,
            dtype=int
        )

        for method in BASE_METHODS:

            votes_mt.loc[
                score_df[method].nlargest(mt).index
            ] += 1

        avg_mt = score_df[BASE_METHODS].mean(axis=1)

        eligible_mt = votes_mt[
            votes_mt >= min_votes
        ].index

        selected_mt = (
            avg_mt.loc[eligible_mt]
            .sort_values(ascending=False)
            .head(mt)
            .index.tolist()
        )

        sensitivity_rows.append({

            "requested_m": mt,

            "selected_count": len(selected_mt),

            "selected_features": ", ".join(selected_mt),

            "overlap_with_m10": len(
                set(selected_mt) & set(selected_features)
            ),

        })

    sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    return {

        "selected_features": selected_features,

        "ensemble_table": ensemble_table,

        "base_method_top_features": base_method_top_features,

        "vote_counts": vote_counts,

        "underfilled": underfilled,

        "sensitivity": sensitivity,

    }

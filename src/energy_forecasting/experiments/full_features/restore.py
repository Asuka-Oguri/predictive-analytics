
"""
Restore previously completed experiments from saved artifacts.

This module reproduces the restoration procedure in
cell 63 of the original ABC notebook.

It does NOT retrain models, rerun Feature Selection,
or rerun Bayesian Optimization.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from energy_forecasting.config import (
    PROJECT_ROOT,
    RUN_ROOT,
    PATHS,
    EXPERIMENT_MODE,
    RANDOM_SEED,
    TEST_SIZE,
    TARGET_RAW,
    TIME_COL,
)

from energy_forecasting.evaluation.metrics import regression_metrics


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def _require_files(required_files):

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing experiment artifacts:\n"
            + "\n".join(missing)
        )


def _load_json(path):

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_optional_csv(path, **kwargs):

    if not path.exists():
        warnings.warn(
            f"Optional CSV not found: {path}",
            stacklevel=2
        )
        return pd.DataFrame()

    return pd.read_csv(path, **kwargs)


# ============================================================
# 2. MAIN RESTORE FUNCTION
# ============================================================

def restore_abc_state(
    validate_model=True,
    create_extended_dirs=True,
    verbose=True,
):
    """
    Restore the completed ABC experiment.

    Returns
    -------
    dict
        A dictionary containing the datasets, scalers,
        fitted model, metrics, feature subsets and paths.
    """

    if EXPERIMENT_MODE != "paper":

        raise ValueError(
            "This restoration targets outputs/paper. "
            f"Current EXPERIMENT_MODE={EXPERIMENT_MODE!r}. "
            "Set ENERGY_EXPERIMENT_MODE=paper before running."
        )

    # --------------------------------------------------------
    # 2.1 Define artifact paths
    # --------------------------------------------------------

    supervised_file = (
        PATHS["processed"] /
        "supervised_dataset.parquet"
    )

    scaler_file = (
        PATHS["checkpoints"] /
        "scalers_and_feature_columns.joblib"
    )

    model_file = (
        PATHS["models"] /
        "S1_LSBoost.joblib"
    )

    results_file = (
        PATHS["metrics"] /
        "paper_models_results.csv"
    )

    required_files = [
        supervised_file,
        scaler_file,
        model_file,
        results_file,
    ]

    _require_files(required_files)

    if verbose:
        print("=" * 65)
        print("RESTORING ABC EXPERIMENT")
        print("=" * 65)

        for path in required_files:
            print("[FOUND]", path.name)

    # --------------------------------------------------------
    # 2.2 Restore the cleaned raw dataframe for EDA notebook
    # --------------------------------------------------------

    from energy_forecasting.config import DATA_PATH

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df_raw = pd.read_csv(DATA_PATH)

    if TIME_COL not in df_raw.columns:
        raise KeyError(
            f"Missing time column: {TIME_COL}"
        )

    if TARGET_RAW not in df_raw.columns:
        raise KeyError(
            f"Missing target column: {TARGET_RAW}"
        )

    df_raw[TIME_COL] = pd.to_datetime(
        df_raw[TIME_COL],
        errors="coerce"
    )

    if df_raw[TIME_COL].isna().any():
        raise ValueError(
            "Invalid timestamps found in raw dataset."
        )

    df_raw = (
        df_raw
        .sort_values(TIME_COL)
        .reset_index(drop=True)
    )

    # Match the safe duplicate-column handling in cell 16.
    df = df_raw.copy()

    rv_identical = False

    if "rv1" in df.columns and "rv2" in df.columns:

        rv_identical = bool(
            df["rv1"].equals(df["rv2"])
        )

        if rv_identical:
            df = df.drop(columns=["rv2"])

    # Match original timestamp validation.
    if df[TIME_COL].duplicated().any():

        raise ValueError(
            "Duplicate timestamps found in raw dataset."
        )

    numeric_columns = (
        df.select_dtypes(include=np.number).columns.tolist()
    )

    if df[numeric_columns].isna().any().any():

        raise ValueError(
            "Missing numeric values found. "
            "Check original preprocessing."
        )

    # Cell 18 default: no outlier deletion.
    REMOVE_OUTLIERS = False

    if verbose:
        print("\nRaw dataframe restored:", df.shape)
        print("rv1 and rv2 identical:", rv_identical)
        print("Outlier deletion:", REMOVE_OUTLIERS)

    # --------------------------------------------------------
    # 2.3 Load processed supervised dataset
    # --------------------------------------------------------

    supervised = pd.read_parquet(
        supervised_file
    )

    scaler_artifact = joblib.load(
        scaler_file
    )

    scaler_X = scaler_artifact["scaler_X"]
    scaler_y = scaler_artifact["scaler_y"]

    feature_columns = list(
        scaler_artifact["feature_columns"]
    )

    missing_columns = [
        col for col in feature_columns
        if col not in supervised.columns
    ]

    if missing_columns:

        raise KeyError(
            "Feature columns missing from supervised dataset: "
            + str(missing_columns)
        )

    if "Appliances_t_plus_1" not in supervised.columns:

        raise KeyError(
            "Missing target Appliances_t_plus_1."
        )

    if TIME_COL not in supervised.columns:

        raise KeyError(
            f"Missing time column {TIME_COL} in supervised data."
        )

    # --------------------------------------------------------
    # 2.4 Reconstruct X_all, y_all and time_all
    # --------------------------------------------------------

    X_all = supervised[feature_columns].copy()

    y_all = (
        supervised["Appliances_t_plus_1"]
        .astype(float)
        .copy()
    )

    time_all = pd.to_datetime(
        supervised[TIME_COL]
    )

    if len(X_all) != len(y_all):

        raise ValueError(
            "X and y have different numbers of samples."
        )

    if len(feature_columns) != len(set(feature_columns)):

        raise ValueError(
            "Duplicate feature names detected."
        )

    # --------------------------------------------------------
    # 2.5 Reconstruct chronological split
    # Same formula as original cell 63.
    # --------------------------------------------------------

    split_idx = int(
        len(X_all) * (1 - TEST_SIZE)
    )

    X_train_raw = X_all.iloc[:split_idx].copy()
    X_test_raw = X_all.iloc[split_idx:].copy()

    y_train_raw = y_all.iloc[:split_idx].copy()
    y_test_raw = y_all.iloc[split_idx:].copy()

    time_train = time_all.iloc[:split_idx].copy()
    time_test = time_all.iloc[split_idx:].copy()

    # --------------------------------------------------------
    # 2.6 Reconstruct scaled X and y
    # --------------------------------------------------------

    X_train = pd.DataFrame(
        scaler_X.transform(X_train_raw),
        columns=feature_columns,
        index=X_train_raw.index,
    )

    X_test = pd.DataFrame(
        scaler_X.transform(X_test_raw),
        columns=feature_columns,
        index=X_test_raw.index,
    )

    y_train = pd.Series(
        scaler_y.transform(
            y_train_raw.to_numpy().reshape(-1, 1)
        ).ravel(),
        index=y_train_raw.index,
        name="y_scaled",
    )

    # Keep test target in original units.
    y_test = y_test_raw.copy()

    # --------------------------------------------------------
    # 2.7 Restore existing metrics and fitted model
    # --------------------------------------------------------

    paper_results = pd.read_csv(
        results_file
    )

    saved_model = joblib.load(
        model_file
    )

    original_model = saved_model["model"]

    s1_features = list(
        saved_model["features"]
    )

    missing_s1 = [
        col for col in s1_features
        if col not in X_test.columns
    ]

    if missing_s1:

        raise KeyError(
            "Model features not found: "
            + str(missing_s1)
        )

    # Find reference result.
    reference_rows = paper_results[
        (paper_results["feature_subset"] == "S1")
        & (paper_results["model"] == "LSBoost")
    ]

    if len(reference_rows) != 1:

        raise ValueError(
            "Expected exactly one S1 / LSBoost reference row; "
            f"found {len(reference_rows)}."
        )

    reference_row = reference_rows.iloc[0]

    # --------------------------------------------------------
    # 2.8 Validate the restored model
    # --------------------------------------------------------

    check_metrics = None
    pred_check = None

    if validate_model:

        pred_check_scaled = original_model.predict(
            X_test[s1_features]
        )

        pred_check = scaler_y.inverse_transform(
            np.asarray(
                pred_check_scaled
            ).reshape(-1, 1)
        ).ravel()

        check_metrics = regression_metrics(
            y_test_raw,
            pred_check
        )

        saved_rmse = float(
            reference_row["RMSE"]
        )

        restored_rmse = float(
            check_metrics["RMSE"]
        )

        if verbose:

            print("\n===== RESTORE VALIDATION =====")

            print("Train rows:", len(X_train))
            print("Test rows:", len(X_test))

            print(
                "Candidate features:",
                len(feature_columns)
            )

            print(
                "S1 features:",
                s1_features
            )

            print("Saved RMSE:", saved_rmse)

            print(
                "Recomputed RMSE:",
                restored_rmse
            )

        if not np.isclose(
            restored_rmse,
            saved_rmse,
            rtol=1e-4,
            atol=1e-4,
        ):

            raise RuntimeError(
                "RMSE mismatch. "
                "Do not continue with extended experiments. "
                f"Saved={saved_rmse}, "
                f"restored={restored_rmse}"
            )

    # --------------------------------------------------------
    # 2.9 Restore Feature Selection artifacts if available
    # --------------------------------------------------------

    fs_dir = PATHS["feature_selection"]

    base_fs_scores = _load_optional_csv(
        fs_dir / "base_fs_relative_scores.csv",
        index_col=0,
    )

    ensemble_table = _load_optional_csv(
        fs_dir / "table5_ensemble_feature_importance.csv",
        index_col=0,
    )

    S1 = _load_json(
        fs_dir / "S1_features.json"
    )

    S2_by_model = _load_json(
        fs_dir / "S2_all_models.json"
    )

    S1S2_by_model = _load_json(
        fs_dir / "S1S2_all_models.json"
    )

    # --------------------------------------------------------
    # 2.10 Restore other existing result files if available
    # --------------------------------------------------------

    baseline_results = _load_optional_csv(
        PATHS["metrics"] / "baseline_results.csv"
    )

    all_results = _load_optional_csv(
        PATHS["metrics"] / "all_models_comparison.csv"
    )

    fs_summary = _load_optional_csv(
        PATHS["reports"] / "table6_selected_feature_subsets.csv"
    )

    predictions_file = (
        PATHS["metrics"] /
        "paper_models_predictions.parquet"
    )

    if predictions_file.exists():

        predictions_all = pd.read_parquet(
            predictions_file
        )

    else:
        predictions_all = pd.DataFrame()

    baseline_predictions_file = (
        PATHS["metrics"] /
        "baseline_predictions.parquet"
    )

    if baseline_predictions_file.exists():

        baseline_predictions_all = pd.read_parquet(
            baseline_predictions_file
        )

    else:
        baseline_predictions_all = pd.DataFrame()

    best_row = _load_json(
        PATHS["reports"] /
        "best_model_summary.json"
    )

    split_info = _load_json(
        PATHS["config"] /
        "split_info.json"
    )

    # --------------------------------------------------------
    # 2.11 Extended experiment directories
    # --------------------------------------------------------

    EXT_ROOT = RUN_ROOT / "extended_experiments"

    E1_DIR = EXT_ROOT / "E1_lag_ablation"
    E2_DIR = EXT_ROOT / "E2_gaussian_robustness"

    if create_extended_dirs:

        E1_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        E2_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------------
    # 2.12 Return restored state
    # --------------------------------------------------------

    state = {

        "PROJECT_ROOT": PROJECT_ROOT,
        "RUN_ROOT": RUN_ROOT,
        "PATHS": PATHS,

        "EXPERIMENT_MODE": EXPERIMENT_MODE,
        "RANDOM_SEED": RANDOM_SEED,
        "TEST_SIZE": TEST_SIZE,

        "TARGET_RAW": TARGET_RAW,
        "TIME_COL": TIME_COL,

        "df_raw": df_raw,
        "df": df,
        "REMOVE_OUTLIERS": REMOVE_OUTLIERS,

        "supervised": supervised,

        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "scaler_artifact": scaler_artifact,

        "feature_columns": feature_columns,

        "X_all": X_all,
        "y_all": y_all,
        "time_all": time_all,

        "split_idx": split_idx,

        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,

        "y_train_raw": y_train_raw,
        "y_test_raw": y_test_raw,

        "time_train": time_train,
        "time_test": time_test,

        "X_train": X_train,
        "X_test": X_test,

        "y_train": y_train,
        "y_test": y_test,

        "paper_results": paper_results,

        "saved_model": saved_model,
        "original_model": original_model,
        "s1_features": s1_features,

        "reference_row": reference_row,
        "check_metrics": check_metrics,
        "pred_check": pred_check,

        "base_fs_scores": base_fs_scores,
        "ensemble_table": ensemble_table,

        "S1": S1 if S1 is not None else s1_features,
        "S2_by_model": S2_by_model or {},
        "S1S2_by_model": S1S2_by_model or {},

        "baseline_results": baseline_results,
        "all_results": all_results,
        "fs_summary": fs_summary,

        "predictions_all": predictions_all,
        "baseline_predictions_all": baseline_predictions_all,

        "best_row": best_row,
        "SPLIT_INFO": split_info,

        "regression_metrics": regression_metrics,

        "EXT_ROOT": EXT_ROOT,
        "E1_DIR": E1_DIR,
        "E2_DIR": E2_DIR,
    }

    if verbose:

        print("\n" + "=" * 65)
        print("RESTORE SUCCESSFUL")
        print("=" * 65)

        print("Project:", PROJECT_ROOT)
        print("Feature columns:", len(feature_columns))
        print("S1 features:", len(s1_features))

        if check_metrics is not None:
            print(
                "Validated RMSE:",
                f"{check_metrics['RMSE']:.7f}"
            )

        print("E1 directory:", E1_DIR)
        print("E2 directory:", E2_DIR)

    return state

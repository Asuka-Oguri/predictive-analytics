
"""
Project configuration for Energy Forecasting.

This module centralizes:
- Project paths
- Experiment settings
- Random seed
- Dataset configuration
- Computational budgets
"""

import os
from pathlib import Path


# ============================================================
# 1. PROJECT ROOT
# ============================================================

# src/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROJECT_NAME = "energy_forecasting_reproduction"
EXPERIMENT_REVISION = "ABC-1.2"


# ============================================================
# 2. EXPERIMENT MODE
# ============================================================

EXPERIMENT_MODE = os.getenv(
    "ENERGY_EXPERIMENT_MODE",
    "paper"
).strip().lower()

if EXPERIMENT_MODE not in {"quick", "paper"}:
    raise ValueError(
        "EXPERIMENT_MODE must be 'quick' or 'paper'."
    )


# ============================================================
# 3. GENERAL CONFIGURATION
# ============================================================

RANDOM_SEED = 42
TEST_SIZE = 0.20

TARGET_RAW = "Appliances"
TIME_COL = "date"

N_FILTER_FEATURES = 10
MIN_VOTES = 2

# The actual notebook uses shift(-1):
# one row ahead = 10 minutes ahead.
FORECAST_HORIZON_STEPS = 1
SAMPLING_INTERVAL_MINUTES = 10


# ============================================================
# 4. COMPUTATIONAL BUDGETS
# Keep the same values as the original notebook
# ============================================================

if EXPERIMENT_MODE == "quick":

    SIFE_POPULATION = 12
    SIFE_ITERATIONS = 3
    SIFE_EVAL_MAX_ROWS = 1000

    BAYES_MAX_TRAIN_ROWS = 1500
    SVR_MAX_TRAIN_ROWS = 1500

    RRELIEFF_UPDATES = 800

    BAYES_ITERATIONS = 3
    BAYES_CV_SPLITS = 2

    SHAP_BACKGROUND_ROWS = 25
    SHAP_EXPLAIN_ROWS = 20

else:

    SIFE_POPULATION = 120
    SIFE_ITERATIONS = 60
    SIFE_EVAL_MAX_ROWS = 1500

    BAYES_MAX_TRAIN_ROWS = 2500
    SVR_MAX_TRAIN_ROWS = 2500

    RRELIEFF_UPDATES = 4000

    BAYES_ITERATIONS = 20
    BAYES_CV_SPLITS = 3

    SHAP_BACKGROUND_ROWS = 40
    SHAP_EXPLAIN_ROWS = 30


# ============================================================
# 5. OUTPUT DIRECTORIES
# ============================================================

RUN_ROOT = (
    PROJECT_ROOT /
    "outputs" /
    EXPERIMENT_MODE
)

PATHS = {

    "raw": PROJECT_ROOT / "data" / "raw",

    "processed": RUN_ROOT / "data" / "processed",

    "checkpoints": RUN_ROOT / "artifacts" / "checkpoints",

    "feature_selection":
        RUN_ROOT / "artifacts" / "feature_selection",

    "models": RUN_ROOT / "artifacts" / "models",

    "metrics": RUN_ROOT / "artifacts" / "metrics",

    "figures": RUN_ROOT / "figures",

    "logs": RUN_ROOT / "logs",

    "reports": RUN_ROOT / "reports",

    "config": RUN_ROOT / "config",
}

DATA_PATH = (
    PATHS["raw"] /
    "KAG_energydata_complete.csv"
)


# ============================================================
# 6. EXPERIMENT CONFIGURATION DICTIONARY
# ============================================================

CONFIG = {

    "project_name": PROJECT_NAME,

    "experiment_revision": EXPERIMENT_REVISION,

    "experiment_mode": EXPERIMENT_MODE,

    "random_seed": RANDOM_SEED,

    "test_size": TEST_SIZE,

    "target_raw": TARGET_RAW,

    "time_col": TIME_COL,

    "forecast_horizon_steps": FORECAST_HORIZON_STEPS,

    "sampling_interval_minutes": SAMPLING_INTERVAL_MINUTES,

    "n_filter_features": N_FILTER_FEATURES,

    "minimum_votes": MIN_VOTES,

    "SIFE_population": SIFE_POPULATION,

    "SIFE_iterations": SIFE_ITERATIONS,

    "SIFE_crossover_probability": 0.6,

    "SIFE_mutation_probability": 0.5,

    "SIFE_w1_error": 0.80,

    "SIFE_w2_subset_size": 0.20,

    "SIFE_eval_max_rows": SIFE_EVAL_MAX_ROWS,

    "Bayesian_Optimization_max_train_rows":
        BAYES_MAX_TRAIN_ROWS,

    "SVR_max_train_rows": SVR_MAX_TRAIN_ROWS,

    "RReliefF_updates": RRELIEFF_UPDATES,

    "Bayesian_Optimization_iterations":
        BAYES_ITERATIONS,

    "Bayesian_Optimization_cv_splits":
        BAYES_CV_SPLITS,

    "SHAP_background_rows": SHAP_BACKGROUND_ROWS,

    "SHAP_explain_rows": SHAP_EXPLAIN_ROWS,
}


# ============================================================
# 7. DIRECTORY INITIALIZATION
# ============================================================

def ensure_output_dirs():

    for folder in PATHS.values():
        folder.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 8. CONFIGURATION SUMMARY
# ============================================================

def print_config():

    print("=" * 55)
    print("ENERGY FORECASTING CONFIGURATION")
    print("=" * 55)

    print("Project root:", PROJECT_ROOT)

    print("Dataset:", DATA_PATH)

    print("Run root:", RUN_ROOT)

    print("Experiment mode:", EXPERIMENT_MODE)

    print("Random seed:", RANDOM_SEED)

    print("Forecast horizon:", FORECAST_HORIZON_STEPS)

    print("Sampling interval:", SAMPLING_INTERVAL_MINUTES)

    print("Dataset exists:", DATA_PATH.exists())

    print("=" * 55)

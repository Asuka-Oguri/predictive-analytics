
# Energy Consumption Forecasting with Feature Selection and Explainable Machine Learning

An academic research project on short-term household energy consumption forecasting using Feature Selection, Machine Learning, Ensemble Forecasting, and Explainable AI (XAI).

The project is based on the methodological framework proposed by Eskandari et al. (2024), adapted to the Appliances Energy Prediction dataset.

**Research note:** This is a methodological implementation using a different dataset from the original paper, not an exact numerical reproduction.

## 1. Research Objectives

- Forecast household energy consumption.
- Investigate the impact of Feature Selection on forecasting performance.
- Compare traditional machine learning and ensemble forecasting models.
- Interpret model predictions using SHAP.
- Evaluate model robustness through additional experiments.

## 2. Dataset

**Appliances Energy Prediction**

- Source: UCI Machine Learning Repository.
- Observations: 19,735.
- Sampling interval: 10 minutes.
- Target: `Appliances`.
- Forecast horizon: one step ahead (10 minutes).

Dataset source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset is not included in Git. Place `KAG_energydata_complete.csv` in:

`data/raw/KAG_energydata_complete.csv`

## 3. Methodology

### Feature Selection

- mRMR
- Random Forest
- RReliefF
- F-test
- Ensemble Filter Feature Selection (S1)
- SIFE Wrapper Feature Selection (S2)
- Hybrid Ensemble Filter-Wrapper (S1S2)

### Forecasting Models

- LASSO
- SVR-Linear
- SVR-RBF
- Gaussian Process Regression (GPR)
- LSBoost

### Explainable AI

- SHAP PermutationExplainer
- Feature attribution and model interpretation

**Terminology:** Ensemble Filter is a feature selection method, whereas Ensemble Forecasting combines multiple forecasting models. They are separate components.

## 4. Experimental Scenarios

### 4.1 Main Experiment – Full Features

The main research pipeline consists of:

- A: Data Preparation and Feature Selection.
- B: Exploratory Data Analysis and Statistics.
- C: Modeling, Evaluation, and SHAP Interpretation.

Additional experiments include feature ablation and Gaussian noise robustness.

### 4.2 Midterm Extension – NoLag

- Removes the `Appliances_t` lag feature.
- Uses 35 candidate features.
- Evaluates the impact of excluding the lag feature.

### 4.3 Final Scenario C – Difference Features

- C54: Intermediate version with 54 candidate features.
- C55: Complete version with 55 candidate features, including `Delta_Appliances`.

### 4.4 Final Scenario D – Ensemble Forecasting

- Baseline Ensemble.
- V2: Ridge Stacking and Diversity.
- V3: Modern 8-Model Ensemble.

### 4.5 Final XAI Analysis

Consolidated SHAP analysis for C55 and D2. D3 explanation was skipped because of a native prediction error during inference.

## 5. Repository Structure

```text
predictive-analytics/
├── data/
│   ├── raw/
│   └── processed/
├── feature_selection/
├── notebooks/
│   ├── 00_main_full_features/
│   ├── 01_midterm/
│   │   ├── C_no_lag/
│   │   └── D_noise_robustness/
│   ├── 02_final/
│   │   ├── C_difference_features/
│   │   └── D_ensemble/
│   └── archive/
├── outputs/
│   └── README.md
├── paper/
├── scripts/
├── src/
│   └── energy_forecasting/
├── tests/
├── pyproject.toml
├── requirements.txt
├── README.md
└── README_VSCODE.md
```

## 6. Installation

Python 3.11 is required.

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project and dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[research,notebooks,dev]"
```

Open the repository root in VS Code and select `.venv` as the Python interpreter and Jupyter kernel.

See `README_VSCODE.md` for additional Windows setup instructions.

## 7. Running Experiments

For the main experiment, follow this order:

1. `01_data_feature_selection.ipynb`
2. `02_eda_statistics.ipynb`
3. `03_modeling_evaluation_xai.ipynb`

For final experiments, execute the relevant Scenario C notebooks before dependent Scenario D notebooks.

Generated experiment outputs and model checkpoints are stored locally.

## 8. Testing

Run the unit tests from the repository root:

```powershell
python -m pytest -q
```

## 9. Outputs and Reproducibility

Generated experiment outputs, trained model checkpoints, and local datasets are excluded from Git to avoid committing large or machine-specific artifacts.

See `outputs/README.md` for the classification of experiment outputs.

Experiments use random seed 42 where configured. Reproducibility may also depend on library versions, hardware, and model implementation.

## 10. Research Reference

Eskandari, H. et al. (2024).

*Innovative framework for accurate and transparent forecasting of energy consumption: A fusion of feature selection and interpretable machine learning.*

Applied Energy, 366, 123314.

https://doi.org/10.1016/j.apenergy.2024.123314

## 11. Academic Scope

This repository contains the implementation, experiments, and supporting materials for an academic research project. Some algorithms are Python implementations or approximations of methods described in the reference paper. Numerical results should therefore be interpreted within the context of the implemented dataset and experimental configurations.

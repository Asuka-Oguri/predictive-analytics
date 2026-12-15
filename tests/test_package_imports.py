from importlib import import_module


def test_core_package_modules_are_importable():
    modules = [
        "energy_forecasting.config",
        "energy_forecasting.evaluation.metrics",
        "energy_forecasting.feature_selection.filters",
        "energy_forecasting.feature_selection.ensemble_filter",
        "energy_forecasting.experiments.full_features.restore",
    ]

    for module_name in modules:
        import_module(module_name)
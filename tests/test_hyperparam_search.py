from pathlib import Path

import numpy as np

from src.pipeline.train import (
    grid_search_random_forest,
    grid_search_svm,
    save_grid_search_results,
)


def make_separable_data(n_per_class: int = 15, dim: int = 4, seed: int = 0):
    rng = np.random.RandomState(seed)
    class0 = rng.normal(loc=-2.0, scale=0.5, size=(n_per_class, dim))
    class1 = rng.normal(loc=2.0, scale=0.5, size=(n_per_class, dim))
    x = np.vstack([class0, class1]).astype(np.float32)
    y = np.array([0] * n_per_class + [1] * n_per_class)
    return x, y


def test_grid_search_svm_finds_reasonable_params() -> None:
    x, y = make_separable_data()
    search = grid_search_svm(x, y, param_grid={"svc__C": [1, 10], "svc__kernel": ["linear"]}, cv=3)

    assert hasattr(search, "best_params_")
    assert search.best_score_ > 0.8  # data is trivially separable


def test_grid_search_random_forest_runs() -> None:
    x, y = make_separable_data()
    search = grid_search_random_forest(x, y, param_grid={"n_estimators": [50], "max_depth": [5]}, cv=3)

    assert hasattr(search, "best_params_")
    assert search.best_score_ > 0.8


def test_save_grid_search_results(tmp_path: Path) -> None:
    x, y = make_separable_data()
    search = grid_search_svm(x, y, param_grid={"svc__C": [1, 10], "svc__kernel": ["linear"]}, cv=3)

    output = save_grid_search_results(search, tmp_path / "grid_search.csv")
    assert output.exists()

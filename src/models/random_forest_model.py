from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_random_forest_pipeline(
    n_estimators: int = 300,
    max_depth: int | None = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Build a Random Forest classifier for binary violence classification."""

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )


__all__ = ["build_random_forest_pipeline"]

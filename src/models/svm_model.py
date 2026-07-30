from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_svm_pipeline(
    C: float = 1.0,
    kernel: str = "rbf",
    gamma: str | float = "scale",
    random_state: int = 42,
) -> Pipeline:
    """Build a scaled SVM pipeline for binary violence classification.

    Wrapping ``StandardScaler`` and ``SVC`` in a single :class:`Pipeline` and
    persisting it as one object (see ``src/pipeline/train.py``) ensures the
    exact same scaling is applied at inference time.
    """

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    C=C,
                    kernel=kernel,
                    gamma=gamma,
                    probability=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


__all__ = ["build_svm_pipeline"]

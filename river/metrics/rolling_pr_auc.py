from __future__ import annotations

from river import base, metrics
from river._river_rust.stats import RsRollingPRAUC
from river.base.estimator import unwrap_estimator
from river.base.typing import ClfTarget

__all__ = ["RollingPRAUC"]


class RollingPRAUC(metrics.base.BinaryMetric):
    """Rolling version of the Area Under the Precision-Recall Area Under Curve metric.

    The RollingPRAUC calculates the AUC-PR using the instances in its window
    of size S. It keeps a queue of the instances, when an instance is added
    and the queue length is equal to S, the last instance is removed.

    The AUC-PR is suitable for evaluating models under unbalanced environments.
    For now, the implementation can deal only with binary scenarios.

    Internally, this class maintains a self-balancing binary search tree to
    efficiently and precisely (i.e., the result is not an approximation)
    compute the AUC-PR considering the current window.

    This implementation is based on the paper "Efficient Prequential AUC-PR
    Computation" (Gomes, Grégio, Alves, and Almeida, 2023):
    https://doi.org/10.1109/ICMLA58977.2023.00335.

    Parameters
    ----------
    window_size
        The max length of the window.
    pos_val
        Value to treat as "positive".

    Examples
    --------
    >>> from river import base, metrics

    >>> y_true = [ 0,  1,  0,  1,  0,  1,  0,  0,   1,  1]
    >>> y_pred = [.3, .5, .5, .7, .1, .3, .1, .4, .35, .8]

    >>> metric = metrics.RollingPRAUC(window_size=4)

    >>> for yt, yp in zip(y_true, y_pred):
    ...     metric.update(yt, yp)

    >>> metric
    RollingPRAUC: 83.33%

    """

    def __init__(self, window_size: int = 1000, pos_val: ClfTarget = True) -> None:
        self.window_size = window_size
        self.pos_val = pos_val
        self._metric = RsRollingPRAUC(int(pos_val), window_size)
        self._buf_labels: list[int] = []
        self._buf_scores: list[float] = []

    def works_with(self, model: base.Estimator) -> bool:
        return (
            super().works_with(model)
            or isinstance(unwrap_estimator(model), base.AnomalyDetector)
            or isinstance(model, base.AnomalyFilter)
        )

    def _flush(self) -> None:
        if self._buf_labels:
            self._metric.update_many(self._buf_labels, self._buf_scores)
            self._buf_labels = []
            self._buf_scores = []

    def update(
        self, y_true: ClfTarget, y_pred: float | dict[ClfTarget, float], w: float = 1.0
    ) -> None:
        if w != 1:
            raise ValueError("RollingPRAUC does not support sample weights")
        p_true = y_pred.get(True, 0.0) if isinstance(y_pred, dict) else y_pred
        self._buf_labels.append(int(y_true))
        self._buf_scores.append(p_true)

    def revert(
        self, y_true: ClfTarget, y_pred: float | dict[ClfTarget, float], w: float = 1.0
    ) -> None:
        if w != 1:
            raise ValueError("RollingPRAUC does not support sample weights")
        self._flush()
        p_true = y_pred.get(True, 0.0) if isinstance(y_pred, dict) else y_pred
        self._metric.revert(int(y_true), p_true)

    @property
    def requires_labels(self) -> bool:
        return False

    @property
    def works_with_weights(self) -> bool:
        return False

    def get(self) -> float:
        self._flush()
        return self._metric.get()

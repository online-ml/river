from __future__ import annotations

from river import metrics

__all__ = ["MAE"]


class MAE(metrics.base.MeanMetric[float, float], metrics.base.RegressionMetric):
    """Mean absolute error.

    Examples
    --------
    >>> from river import metrics

    >>> y_true = [3, -0.5, 2, 7]
    >>> y_pred = [2.5, 0.0, 2, 8]

    >>> metric = metrics.MAE()

    >>> for yt, yp in zip(y_true, y_pred):
    ...     metric.update(yt, yp)
    ...     print(metric.get())
    0.5
    0.5
    0.333
    0.5

    >>> metric
    MAE: 0.5

    """

    def _eval(self, y_true: float, y_pred: float) -> float:
        return abs(y_true - y_pred)

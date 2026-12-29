from __future__ import annotations

from river import metrics, stats

__all__ = ["R2"]


class R2(metrics.base.RegressionMetric):
    """Coefficient of determination ($R^2$) score.

    The coefficient of determination, denoted $R^2$ or $r^2$, is the proportion
    of the variance in the dependent variable that is predictable from the
    independent variable(s). [^1]

    Best possible score is 1.0 and it can be negative (because the model can be
    arbitrarily worse). A constant model that always predicts the expected
    value of $y$, disregarding the input features, would get a $R^2$ score of
    0.0.

    $R^2$ is not defined when less than 2 samples have been observed. This
    implementation returns 0.0 in this case.

    Examples
    --------
    >>> from river import metrics

    >>> y_true = [3, -0.5, 2, 7]
    >>> y_pred = [2.5, 0.0, 2, 8]

    >>> metric = metrics.R2()

    >>> for yt, yp in zip(y_true, y_pred):
    ...     metric.update(yt, yp)
    ...     print(metric.get())
    0.0
    0.9183
    0.9230
    0.9486

    References
    ----------
    [^1]: [Coefficient of determination (Wikipedia)](https://en.wikipedia.org/wiki/Coefficient_of_determination)

    """

    def __init__(self) -> None:
        self._y_var = stats.Var()
        self._total_sum_of_squares: float = 0
        self._residual_sum_of_squares: float = 0

    @property
    def bigger_is_better(self) -> bool:
        return True

    def update(self, y_true: float, y_pred: float, w: float = 1.0) -> None:
        self._y_var.update(y_true, w=w)
        squared_error = (y_true - y_pred) * (y_true - y_pred) * w
        self._residual_sum_of_squares += squared_error

    def revert(self, y_true: float, y_pred: float, w: float = 1.0) -> None:
        self._y_var.update(y_true, w=-w)
        self._residual_sum_of_squares -= (y_true - y_pred) * (y_true - y_pred) * w

    def get(self) -> float:
        if self._y_var.mean.n > 1:
            try:
                total_sum_of_squares = (self._y_var.mean.n - 1) * self._y_var.get()
                return 1 - (self._residual_sum_of_squares / total_sum_of_squares)
            except ZeroDivisionError:
                return 0.0

        # Not defined for n_samples < 2
        return 0.0

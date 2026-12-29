from __future__ import annotations

import operator
import warnings

from scipy import integrate

from river import base, metrics
from river._river_rust.stats import RsROCAUC
from river.base.estimator import unwrap_estimator
from river.base.typing import ClfTarget

__all__ = ["ROCAUC"]


class ROCAUC(metrics.base.BinaryMetric):
    """Receiver Operating Characteristic Area Under the Curve.

    By default, this metric calculates exact ROC AUC over the scores it receives. It stores one
    entry per distinct score and gives ties half credit. Use `utils.Rolling` to limit the metric
    to a window of recent observations.

    Parameters
    ----------
    n_thresholds
        Deprecated. Use the fixed-threshold approximation for scores in `[0, 1]`.
        Use `decimals` to round scores.
    pos_val
        Value to treat as "positive".
    decimals
        Round each score to this number of decimal places before calculating AUC.
        Lower precision can reduce memory use by reducing the number of distinct scores.

    Examples
    --------
    >>> from river import base, metrics

    >>> y_true = [ 0,  0,   1,  1]
    >>> y_pred = [.1, .4, .35, .8]

    >>> metric = metrics.ROCAUC()

    >>> for yt, yp in zip(y_true, y_pred):
    ...     metric.update(yt, yp)

    >>> metric
    ROCAUC: 75.00%

    """

    decimals: int | None = None
    pos_val: ClfTarget

    def __init__(
        self,
        n_thresholds: int | None = None,
        pos_val: ClfTarget = True,
        *,
        decimals: int | None = None,
    ) -> None:
        self.n_thresholds = n_thresholds
        self.pos_val = pos_val
        self.decimals = None if decimals is None else operator.index(decimals)
        if n_thresholds is None:
            self._metric = RsROCAUC()
            return
        if decimals is not None:
            raise ValueError("n_thresholds and decimals are mutually exclusive")
        if n_thresholds < 2:
            raise ValueError("n_thresholds must be at least 2")
        warnings.warn(
            "ROCAUC(n_thresholds=...) is deprecated and will be removed in a future release. "
            "Use ROCAUC(decimals=...) to round scores.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.thresholds = [i / (n_thresholds - 1) for i in range(n_thresholds)]
        self.thresholds[0] -= 1e-7
        self.thresholds[-1] += 1e-7
        self.cms = [metrics.ConfusionMatrix() for _ in range(n_thresholds)]

    def works_with(self, model: base.Estimator) -> bool:
        return (
            super().works_with(model)
            or isinstance(unwrap_estimator(model), base.AnomalyDetector)
            or isinstance(model, base.AnomalyFilter)
        )

    def update(
        self, y_true: ClfTarget, y_pred: float | dict[ClfTarget, float], w: float = 1.0
    ) -> None:
        score = y_pred.get(self.pos_val, 0.0) if isinstance(y_pred, dict) else y_pred
        positive = y_true == self.pos_val
        if self.n_thresholds is None:
            if self.decimals is not None:
                score = round(float(score), self.decimals)
            self._metric.update(bool(positive), score, w)
        else:
            for threshold, cm in zip(self.thresholds, self.cms):
                cm.update(positive, score > threshold, w)

    def revert(
        self, y_true: ClfTarget, y_pred: float | dict[ClfTarget, float], w: float = 1.0
    ) -> None:
        score = y_pred.get(self.pos_val, 0.0) if isinstance(y_pred, dict) else y_pred
        positive = y_true == self.pos_val
        if self.n_thresholds is None:
            if self.decimals is not None:
                score = round(float(score), self.decimals)
            self._metric.revert(bool(positive), score, w)
        else:
            for threshold, cm in zip(self.thresholds, self.cms):
                cm.revert(positive, score > threshold, w)

    @property
    def requires_labels(self) -> bool:
        return False

    def get(self) -> float:
        if self.n_thresholds is None:
            return self._metric.get()

        tprs: list[float] = [0] * self.n_thresholds
        fprs: list[float] = [0] * self.n_thresholds

        def safe_div(a: float, b: float) -> float:
            try:
                return a / b
            except ZeroDivisionError:
                return 0.0

        for i, cm in enumerate(self.cms):
            tp = cm.true_positives(True)
            tn = cm.true_negatives(True)
            fp = cm.false_positives(True)
            fn = cm.false_negatives(True)

            tprs[i] = safe_div(a=tp, b=tp + fn)
            fprs[i] = safe_div(a=fp, b=fp + tn)

        area: float = integrate.trapezoid(x=fprs, y=tprs)
        return -area

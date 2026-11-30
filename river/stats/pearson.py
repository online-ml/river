from __future__ import annotations

import math

import numpy as np

from river import stats


class PearsonCorr(stats.base.Bivariate):
    """Online Pearson correlation.

    Parameters
    ----------
    ddof
        Delta Degrees of Freedom.

    Attributes
    ----------
    var_x : stats.Var
        Running variance of `x`.
    var_y : stats.Var
        Running variance of `y`.
    cov_xy : stats.Cov
        Running covariance of `x` and `y`.

    Examples
    --------
    >>> from river import stats

    >>> x = [0, 0, 0, 1, 1, 1, 1]
    >>> y = [0, 1, 2, 3, 4, 5, 6]

    >>> pearson = stats.PearsonCorr()

    >>> for xi, yi in zip(x, y):
    ...     pearson.update(xi, yi)
    ...     print(pearson.get())
    0
    0
    0
    0.774596
    0.866025
    0.878310
    0.866025

    You can also do this in a rolling fashion:

    >>> from river import utils

    >>> x = [0, 0, 0, 1, 1, 1, 1]
    >>> y = [0, 1, 2, 3, 4, 5, 6]

    >>> pearson = utils.Rolling(stats.PearsonCorr, window_size=4)

    >>> for xi, yi in zip(x, y):
    ...     pearson.update(xi, yi)
    ...     print(f"{pearson.get():.6f}")
    0.000000
    0.000000
    0.000000
    0.774597
    0.894427
    0.774597
    0.000000

    """

    __deepcopy__ = stats.base.StateDeepCopy()

    def __init__(self, ddof: int = 1) -> None:
        self.var_x = stats.Var(ddof=ddof)
        self.var_y = stats.Var(ddof=ddof)
        self.cov_xy = stats.Cov(ddof=ddof)

    @property
    def ddof(self) -> int:
        return self.cov_xy.ddof

    def update(self, x: float, y: float) -> None:
        self.var_x.update(x)
        self.var_y.update(y)
        self.cov_xy.update(x, y)

    def update_many(self, X: np.ndarray, Y: np.ndarray) -> None:
        self.var_x.update_many(X)
        self.var_y.update_many(Y)
        self.cov_xy.update_many(X, Y)

    def revert(self, x: float, y: float) -> None:
        self.var_x.revert(x)
        self.var_y.revert(y)
        self.cov_xy.revert(x, y)

    def get(self) -> float:
        var_x = self.var_x.get()
        var_y = self.var_y.get()
        if var_x and var_y:
            return self.cov_xy.get() / (math.sqrt(var_x) * math.sqrt(var_y))
        return 0

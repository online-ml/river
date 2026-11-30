from __future__ import annotations

import copy

import numpy as np

from river import stats


class Cov(stats.base.Bivariate):
    r"""Covariance.

    Parameters
    ----------
    ddof
        Delta Degrees of Freedom.

    Examples
    --------
    >>> from river import stats

    >>> x = [-2.1,  -1,  4.3]
    >>> y = [   3, 1.1, 0.12]

    >>> cov = stats.Cov()

    >>> for xi, yi in zip(x, y):
    ...     cov.update(xi, yi)
    ...     print(cov.get())
    0.0
    -1.044999
    -4.286

    This class has a `revert` method, and can thus be wrapped by `utils.Rolling`:

    >>> from river import utils

    >>> x = [-2.1,  -1, 4.3, 1, -2.1,  -1, 4.3]
    >>> y = [   3, 1.1, .12, 1,    3, 1.1, .12]

    >>> rcov = utils.Rolling(stats.Cov, window_size=3)

    >>> for xi, yi in zip(x, y):
    ...     rcov.update(xi, yi)
    ...     print(rcov.get())
    0.0
    -1.045
    -4.286
    -1.382
    -4.589
    -1.415
    -4.286

    Notes
    -----
    The outcomes of the incremental and parallel updates are consistent with numpy's
    batch processing when $\text{ddof} \le 1$.

    References
    ----------
    [^1]: [Wikipedia article on algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Covariance)
    [^2]: Schubert, E. and Gertz, M., 2018, July. Numerically stable parallel computation of
    (co-) variance. In Proceedings of the 30th International Conference on Scientific and
    Statistical Database Management (pp. 1-12).

    """

    def __init__(self, ddof: int = 1) -> None:
        self.ddof = ddof
        self.mean_x = stats.Mean()
        self.mean_y = stats.Mean()
        self._population_cov = 0.0

    @property
    def n(self) -> float:
        return self.mean_x.n

    def update(self, x: float, y: float, w: float = 1.0) -> None:
        if not w:
            return
        mean_x, mean_y = self.mean_x, self.mean_y
        dx = x - mean_x._mean
        mean_x.update(x, w)
        mean_y.n = mean_x.n
        mean_y._weight_error = mean_x._weight_error
        fraction = w / mean_x.n
        mean_y._mean += fraction * (y - mean_y._mean)
        cross = (fraction * dx) * (y - mean_y._mean)
        self._population_cov += cross - fraction * self._population_cov

    def revert(self, x: float, y: float, w: float = 1.0) -> None:
        if not w:
            return
        dx = x - self.mean_x._mean
        self.mean_x.revert(x, w)
        self.mean_y.revert(y, w)
        n = self.mean_x.n
        if n == 0:
            self._population_cov = 0.0
            return

        dy = y - self.mean_y._mean
        fraction = w / n
        self._population_cov -= (fraction * dx) * dy - fraction * self._population_cov

    def update_many(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) == 0:
            return

        dx = X - self.mean_x.get()
        self.mean_x.update_many(X)
        self.mean_y.update_many(Y)
        cross = ((dx / self.n) * (Y - self.mean_y.get())).sum().item()
        self._population_cov += cross - (len(X) / self.n) * self._population_cov

    def get(self) -> float:
        n = self.mean_x.n
        if n > self.ddof:
            return self._population_cov * (n / (n - self.ddof))
        return 0.0

    @property
    def cov(self) -> float:
        return self.get()

    @classmethod
    def _from_state(
        cls, n: float, mean_x: float, mean_y: float, cov: float, *, ddof: int = 1
    ) -> Cov:
        new = cls(ddof=ddof)
        new.mean_x = stats.Mean._from_state(n, mean_x)
        new.mean_y = stats.Mean._from_state(n, mean_y)
        if n and n > ddof:
            new._population_cov = cov * ((n - ddof) / n)
        return new

    def __iadd__(self, other: Cov) -> Cov:
        if other.n == 0:
            return self

        weight = other.n
        mean_x = other.mean_x.get()
        mean_y = other.mean_y.get()
        old_n = self.n
        dx = self.mean_x.get() - mean_x
        dy = self.mean_y.get() - mean_y
        self.mean_x += other.mean_x
        self.mean_y += other.mean_y
        left = old_n / self.n
        right = weight / self.n
        self._population_cov = (
            left * self._population_cov + right * other._population_cov + (left * dx) * (right * dy)
        )

        return self

    def __add__(self, other: Cov) -> Cov:
        result = copy.deepcopy(self)
        result += other
        return result

    def __isub__(self, other: Cov) -> Cov:
        if other.n == 0:
            return self

        total = self.n
        weight = other.n
        self.mean_x -= other.mean_x
        self.mean_y -= other.mean_y
        if not self.n:
            self._population_cov = 0.0
            return self

        removed = weight / total
        dx = self.mean_x.get() - other.mean_x.get()
        dy = self.mean_y.get() - other.mean_y.get()
        self._population_cov = (self._population_cov - removed * other._population_cov) / (
            self.n / total
        ) - (removed * dx) * dy

        return self

    def __sub__(self, other: Cov) -> Cov:
        result = copy.deepcopy(self)
        result -= other
        return result

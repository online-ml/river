from __future__ import annotations

import copy

import numpy as np

from river import stats


class Var(stats.base.Univariate):
    r"""Running variance using Welford's algorithm.

    Parameters
    ----------
    ddof
        Delta Degrees of Freedom. The divisor used in calculations is `n - ddof`, where `n`
        represents the number of seen elements.

    Attributes
    ----------
    mean
        It is necessary to calculate the mean of the data in order to calculate its variance.

    Notes
    -----
    The outcomes of the incremental and parallel updates are consistent with numpy's
    batch processing when $\text{ddof} \le 1$.

    Examples
    --------
    >>> from river import stats

    >>> X = [3, 5, 4, 7, 10, 12]

    >>> var = stats.Var()
    >>> for x in X:
    ...     var.update(x)
    ...     print(var.get())
    0.0
    2.0
    1.0
    2.916666
    7.7
    12.56666

    You can measure a rolling variance by using a `utils.Rolling` wrapper:

    >>> from river import utils

    >>> X = [1, 4, 2, -4, -8, 0]
    >>> rvar = utils.Rolling(stats.Var, window_size=3, ddof=1)
    >>> for x in X:
    ...     rvar.update(x)
    ...     print(rvar.get())
    0.0
    4.5
    2.333333
    17.333333
    25.333333
    16.0

    References
    ----------
    [^1]: [Wikipedia article on algorithms for calculating variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Covariance)
    [^2]: [Chan, T.F., Golub, G.H. and LeVeque, R.J., 1983. Algorithms for computing the sample variance: Analysis and recommendations. The American Statistician, 37(3), pp.242-247.](https://amstat.tandfonline.com/doi/abs/10.1080/00031305.1983.10483115)
    [^3]: Schubert, E. and Gertz, M., 2018, July. Numerically stable parallel computation of
    (co-)variance. In Proceedings of the 30th International Conference on Scientific and
    Statistical Database Management (pp. 1-12).

    """

    def __init__(self, ddof: int = 1) -> None:
        self.ddof = ddof
        self.mean = stats.Mean()
        self._population_var = 0.0

    @property
    def n(self) -> float:
        return self.mean.n

    def update(self, x: float, w: float = 1.0) -> None:
        if not w:
            return
        mean_old = self.mean._mean
        self.mean.update(x, w)
        fraction = w / self.mean.n
        contribution = (fraction * (x - mean_old)) * (x - self.mean._mean)
        self._population_var += contribution - fraction * self._population_var

    def revert(self, x: float, w: float = 1.0) -> None:
        if not w:
            return
        mean_old = self.mean._mean
        self.mean.revert(x, w)
        n = self.mean.n
        if not n:
            self._population_var = 0.0
            return
        fraction = w / n
        contribution = (fraction * (x - mean_old)) * (x - self.mean._mean)
        self._population_var = max(
            self._population_var + (fraction * self._population_var - contribution), 0.0
        )

    def update_many(self, X: np.ndarray) -> None:
        if len(X) == 0:
            return
        mean_old = self.mean.get()
        self.mean.update_many(X)
        mean_new = self.mean.get()
        cross = (((X - mean_old) / self.n) * (X - mean_new)).sum().item()
        self._population_var += cross - (len(X) / self.n) * self._population_var

    def get(self) -> float:
        n = self.mean.n
        if n > self.ddof:
            return self._population_var * (n / (n - self.ddof))
        return 0.0

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        if "_S" in self.__dict__:
            old_sum = self.__dict__.pop("_S")
            self._population_var = old_sum / self.n if self.n else 0.0

    @classmethod
    def _from_state(cls, n: float, m: float, var: float, *, ddof: int = 1) -> Var:
        new = cls(ddof=ddof)
        new.mean = stats.Mean._from_state(n, m)  # noqa
        if n and n > ddof:
            new._population_var = ((n - ddof) / n) * var
        return new

    def __iadd__(self, other: Var) -> Var:
        if not other.n:
            return self
        old_n, weight = self.n, other.n
        delta = self.mean.get() - other.mean.get()
        self.mean += other.mean
        left, right = old_n / self.n, weight / self.n
        self._population_var = (
            left * self._population_var
            + right * other._population_var
            + (left * delta) * (right * delta)
        )
        return self

    def __add__(self, other: Var) -> Var:
        result = copy.deepcopy(self)
        result += other
        return result

    def __isub__(self, other: Var) -> Var:
        if not other.n:
            return self
        total, weight = self.n, other.n
        self.mean -= other.mean
        if not self.n:
            self._population_var = 0.0
            return self
        removed = weight / total
        delta = self.mean.get() - other.mean.get()
        self._population_var = max(
            (self._population_var - removed * other._population_var) / (self.n / total)
            - (removed * delta) * delta,
            0.0,
        )
        return self

    def __sub__(self, other: Var) -> Var:
        result = copy.deepcopy(self)
        result -= other
        return result

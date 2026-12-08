from __future__ import annotations

import copy

import numpy as np

from river import stats
from river._river_rust.stats import RsMean


class Mean(stats.base.Univariate):
    """Running mean.

    Attributes
    ----------
    n : float
        The current sum of weights. If each passed weight was 1, then this is equal to the number
        of seen observations.

    Examples
    --------
    >>> from river import stats

    >>> X = [-5, -3, -1, 1, 3, 5]
    >>> mean = stats.Mean()
    >>> for x in X:
    ...     mean.update(x)
    ...     print(mean.get())
    -5.0
    -4.0
    -3.0
    -2.0
    -1.0
    0.0

    You can calculate a rolling average by wrapping a `utils.Rolling` around:

    >>> from river import utils

    >>> X = [1, 2, 3, 4, 5, 6]
    >>> rmean = utils.Rolling(stats.Mean, window_size=2)

    >>> for x in X:
    ...     rmean.update(x)
    ...     print(rmean.get())
    1.0
    1.5
    2.5
    3.5
    4.5
    5.5

    References
    ----------
    [^1]: [West, D. H. D. (1979). Updating mean and variance estimates: An improved method. Communications of the ACM, 22(9), 532-535.](https://dl.acm.org/doi/10.1145/359146.359153)
    [^2]: [Finch, T., 2009. Incremental calculation of weighted mean and variance. University of Cambridge, 4(11-5), pp.41-42.](https://fanf2.user.srcf.net/hermes/doc/antiforgery/stats.pdf)
    [^3]: [Chan, T.F., Golub, G.H. and LeVeque, R.J., 1983. Algorithms for computing the sample variance: Analysis and recommendations. The American Statistician, 37(3), pp.242-247.](https://amstat.tandfonline.com/doi/abs/10.1080/00031305.1983.10483115)

    """

    __deepcopy__ = stats.base.StateDeepCopy()
    _rolling_replace = staticmethod(RsMean._rolling_replace)

    def __init__(self) -> None:
        self._stat = RsMean()

    @property
    def n(self) -> float:
        return self._stat.n

    def update(self, x: float, w: float = 1.0) -> None:
        self._stat.update(x, w)

    def update_many(self, X: np.ndarray) -> None:
        if len(X):
            self.update(np.mean(X).item(), float(len(X)))

    def revert(self, x: float, w: float = 1.0) -> None:
        self._stat.revert(x, w)

    def get(self) -> float:
        return self._stat.get()

    @classmethod
    def _from_state(cls, n: float, mean: float) -> Mean:
        new = cls()
        new._stat = RsMean(n, mean)
        return new

    def __iadd__(self, other: Mean) -> Mean:
        self._stat = RsMean.combine(self._stat, other._stat, False)
        return self

    def __add__(self, other: Mean) -> Mean:
        result = copy.deepcopy(self)
        result += other
        return result

    def __isub__(self, other: Mean) -> Mean:
        self._stat = RsMean.combine(self._stat, other._stat, True)
        return self

    def __sub__(self, other: Mean) -> Mean:
        result = copy.deepcopy(self)
        result -= other
        return result


class BayesianMean(stats.base.Univariate):
    """Estimates a mean using outside information.

    Parameters
    ----------
    prior
    prior_weight

    References
    ----------
    [^1]: [Additive smoothing](https://en.wikipedia.org/wiki/Additive_smoothing)
    [^2]: [Bayesian average](https://en.wikipedia.org/wiki/Bayesian_average)
    [^3]: [Practical example of Bayes estimators](https://en.wikipedia.org/wiki/Bayes_estimator#Practical_example_of_Bayes_estimators)

    """

    def __init__(self, prior: float, prior_weight: float) -> None:
        self.prior = prior
        self.prior_weight = prior_weight
        self._mean = Mean()

    @property
    def name(self) -> str:
        return "bayes_mean"

    def update(self, x: float) -> None:
        self._mean.update(x)

    def revert(self, x: float) -> None:
        self._mean.revert(x)

    def get(self) -> float:
        # Uses the notation from https://en.wikipedia.org/wiki/Bayes_estimator#Practical_example_of_Bayes_estimators
        R = self._mean.get()
        v = self._mean.n
        m = self.prior_weight
        C = self.prior

        return (v / (v + m)) * R + (m / (v + m)) * C

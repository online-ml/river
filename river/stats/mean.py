from __future__ import annotations

import copy

import numpy as np

from river import stats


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

    def __init__(self) -> None:
        self.n = 0.0
        self._weight_error: float | None = None
        self._mean = 0.0

    def _with_weight(self, w: float) -> tuple[float, float | None]:
        total = self.n + w
        added = total - self.n
        roundoff = (self.n - (total - added)) + (w - added)
        correction = (self._weight_error or 0.0) + roundoff
        result = total + correction
        error = correction - (result - total)
        return result, None if not error and result.is_integer() else error

    def update(self, x: float, w: float = 1.0) -> None:
        if not w:
            return
        previous_count = self.n
        count = previous_count + w
        if self._weight_error is not None or w != 1.0 or count - previous_count != 1.0:
            count, self._weight_error = self._with_weight(w)
        self.n = count
        fraction = w / count
        self._mean += fraction * (x - self._mean)

    def update_many(self, X: np.ndarray) -> None:
        if len(X):
            self.update(np.mean(X).item(), float(len(X)))

    def revert(self, x: float, w: float = 1.0) -> None:
        if not w:
            return
        count, error = self._with_weight(-w)
        if count < 0:
            raise ValueError("Cannot go below 0")
        self.n, self._weight_error = count, error
        if count == 0:
            self._mean = 0.0
        else:
            self._mean -= (w / count) * (x - self._mean)

    def __setstate__(self, state: dict[str, object]) -> None:
        super().__setstate__(state)
        if "_weight_error" not in self.__dict__:
            self.n = float(self.n)
            self._weight_error = None if self.n.is_integer() else 0.0

    def get(self) -> float:
        return self._mean

    @classmethod
    def _from_state(cls, n: float, mean: float) -> Mean:
        new = cls()
        new.n = float(n)
        new._weight_error = None if new.n.is_integer() else 0.0
        new._mean = mean

        return new

    def __iadd__(self, other: Mean) -> Mean:
        old_n = self.n
        weight, error = other.n, other._weight_error
        self.n, self._weight_error = self._with_weight(weight)
        if error:
            self.n, self._weight_error = self._with_weight(error)
        if self.n:
            self._mean = (old_n / self.n) * self._mean + (weight / self.n) * other.get()
        return self

    def __add__(self, other: Mean) -> Mean:
        result = copy.deepcopy(self)
        result += other
        return result

    def __isub__(self, other: Mean) -> Mean:
        weight, error, mean = other.n, other._weight_error, other.get()
        self.n, self._weight_error = self._with_weight(-weight)
        if error:
            self.n, self._weight_error = self._with_weight(-error)
        if self.n > 0:
            self._mean += (weight / self.n) * (self._mean - mean)
        else:
            self.n = 0.0
            self._weight_error = None
            self._mean = 0.0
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

from __future__ import annotations

import math
import typing

import numpy as np
from scipy.stats import multivariate_normal

from river import covariance, stats, utils
from river._river_rust.stats import RsGaussian
from river.proba import base

if typing.TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray

__all__ = ["Gaussian", "MultivariateGaussian"]


class Gaussian(base.ContinuousDistribution):
    """Normal distribution with parameters mu and sigma.

    Parameters
    ----------
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    >>> from river import proba

    >>> p = proba.Gaussian()
    >>> p.update(6)
    >>> p.update(7)

    >>> p
    𝒩(μ=6.500, σ=0.707)

    >>> p(6.5)
    0.564189

    >>> p.revert(7)
    >>> p
    𝒩(μ=6.000, σ=0.000)

    """

    def __init__(self, seed: int | None = None):
        super().__init__(seed)
        self._gaussian = RsGaussian()

    @classmethod
    def _from_state(
        cls, n: float, m: float, var: float, ddof: int, seed: int | None = None
    ) -> typing.Self:
        new = cls(seed=seed)
        new._gaussian = RsGaussian(ddof=ddof, n=n, mean=m, variance=var)
        return new

    @property
    def n_samples(self) -> float:
        return self._gaussian.n_samples

    @property
    def mu(self) -> float:
        return self._gaussian.mean

    @property
    def sigma(self) -> float:
        return self._gaussian.standard_deviation

    @property
    def _variance(self) -> float:
        return self._gaussian.variance

    def __repr__(self) -> str:
        return f"𝒩(μ={self.mu:.3f}, σ={self.sigma:.3f})"

    def update(self, x: float, w: float = 1.0) -> None:
        self._gaussian.update(x, w)

    def _update_many(self, X: np.ndarray) -> None:
        if len(X):
            mean = np.mean(X).item()
            self._gaussian.update_batch(
                len(X),
                mean,
                np.sum(np.square(X - mean)).item(),
            )

    def _pdf_many(self, X: np.ndarray) -> np.ndarray:
        variance = self._variance
        if variance <= 0.0:
            return np.zeros(X.shape)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            density = np.exp(-np.square(X - self.mu) / (2.0 * variance))
            density /= math.sqrt(math.tau * variance)
        return density

    def revert(self, x: float, w: float = 1.0) -> None:
        self._gaussian.revert(x, w)

    def __call__(self, x: float) -> float:
        return self._gaussian.pdf(x)

    def log_pdf(self, x: float) -> float:
        """Log of the probability density function.

        This is more efficient and numerically stable than ``math.log(self(x))``
        because it avoids the ``exp`` / ``sqrt`` round-trip.
        """
        return self._gaussian.log_pdf(x)

    def cdf(self, x: float) -> float:
        return self._gaussian.cdf(x)

    def sample(self) -> float:
        return self._rng.gauss(self.mu, self.sigma)

    @property
    def mode(self) -> float:
        return self.mu


class MultivariateGaussian(base.MultivariateContinuousDistribution):
    """Multivariate normal distribution with parameters mu and var.

    Parameters
    ----------
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from river import proba

    >>> np.random.seed(42)
    >>> X = pd.DataFrame(
    ...     np.random.random((8, 3)),
    ...     columns=["red", "green", "blue"]
    ... )
    >>> X
            red     green      blue
    0  0.374540  0.950714  0.731994
    1  0.598658  0.156019  0.155995
    2  0.058084  0.866176  0.601115
    3  0.708073  0.020584  0.969910
    4  0.832443  0.212339  0.181825
    5  0.183405  0.304242  0.524756
    6  0.431945  0.291229  0.611853
    7  0.139494  0.292145  0.366362


    >>> p = proba.MultivariateGaussian(seed=42)
    >>> p.n_samples
    0.0

    >>> for x in X.to_dict(orient="records"):
    ...     p.update(x)
    >>> p.var
               blue     green       red
    blue   0.076119  0.020292 -0.010128
    green  0.020292  0.112931 -0.053268
    red   -0.010128 -0.053268  0.078961

    Retrieving current state in nice format is simple
    >>> p
    𝒩(
        μ=(0.518, 0.387, 0.416),
        σ^2=(
            [0.076 0.020 -0.010]
            [0.020 0.113 -0.053]
            [-0.010 -0.053 0.079]
        )
    )

    To retrieve number of samples and mode:

    >>> p.n_samples
    8.0
    >>> p.mode
    {'blue': 0.5179..., 'green': 0.3866..., 'red': 0.4158...}

    To retrieve the PDF and CDF:

    >>> p(x)
    0.97967...
    >>> p.cdf(x)
    0.005096...

    To sample data from distribution:

    >>> p.sample()
    {'blue': -0.179..., 'green': -0.051..., 'red': 0.376...}

    MultivariateGaussian works with `utils.Rolling`:

    >>> from river import utils

    >>> p = utils.Rolling(MultivariateGaussian, window_size=5)
    >>> for x in X.to_dict(orient="records"):
    ...     p.update(x)
    >>> p.var
               blue     green       red
    blue   0.087062 -0.022873  0.007765
    green -0.022873  0.014279 -0.025181
    red    0.007765 -0.025181  0.095066

    MultivariateGaussian works with `utils.TimeRolling`:

    >>> from datetime import datetime as dt, timedelta as td
    >>> X.index = [dt(2023, 3, 28, 0, 0, 0) + td(seconds=x) for x in range(8)]
    >>> p = utils.TimeRolling(MultivariateGaussian, period=td(seconds=5))
    >>> for t, x in X.iterrows():
    ...     p.update(x.to_dict(), t=t)
    >>> p.var
               blue     green       red
    blue   0.087062 -0.022873  0.007765
    green -0.022873  0.014279 -0.025181
    red    0.007765 -0.025181  0.095066

    Variance on diagonal is consistent with `proba.Gaussian`.

    >>> multi = proba.MultivariateGaussian()
    >>> single = proba.Gaussian()
    >>> for x in X.to_dict(orient='records'):
    ...     multi.update(x)
    ...     single.update(x['blue'])
    >>> multi.mu['blue'] == single.mu
    True
    >>> import math
    >>> math.isclose(multi.sigma['blue']['blue'], single.sigma)
    True

    """

    def __init__(self, seed: int | None = None):
        super().__init__(seed)
        self._var = covariance.EmpiricalCovariance(ddof=1)

    @classmethod
    def _from_state(
        cls,
        n: int,
        mean: dict[typing.Any, float],
        cov: float | dict[tuple[typing.Any, typing.Any], float],
        ddof: int,
        seed: int | None = None,
    ) -> typing.Self:
        new = cls(seed)
        new._var = covariance.EmpiricalCovariance._from_state(n, mean, cov, ddof=ddof)
        return new

    @property
    def n_samples(self) -> float:
        if not self._var.matrix:
            return 0.0
        else:
            return typing.cast(stats.Var, list(self._var.matrix.values())[-1]).mean.n

    @property
    def mu(self) -> dict[typing.Any, float]:
        """The mean value of the distribution."""
        return {
            key1: values.mean.get()
            for (key1, key2), values in sorted(self._var.matrix.items())
            if key1 == key2
        }

    @property
    def _variables(self) -> list[typing.Any]:
        return sorted(list({var for cov in self._var.matrix.keys() for var in cov}))

    def _covariance_array(self) -> tuple[list[typing.Any], NDArray[np.float64]]:
        variables = self._variables
        cov_array = np.zeros((len(variables), len(variables)))

        for i in range(len(variables)):
            for j in range(i, len(variables)):
                cov = self._var[(variables[i], variables[j])].get()
                cov_array[i, j] = cov
                cov_array[j, i] = cov

        return variables, cov_array

    @property
    def var(self) -> pd.DataFrame:
        """The variance of the distribution."""
        pd = utils.pandas.import_pandas()
        variables, cov_array = self._covariance_array()
        return pd.DataFrame(cov_array, index=variables, columns=variables)

    @property
    def sigma(self) -> pd.DataFrame:
        """The standard deviation of the distribution."""
        return self.var**0.5

    def __repr__(self) -> str:
        mu_str = ", ".join(f"{m:.3f}" for m in self.mu.values())
        _, cov_array = self._covariance_array()
        var_str = "\n".join(" ".join(f"{value:0.3f}" for value in row) for row in cov_array)
        var_str = "        [" + var_str.replace("\n", "]\n        [") + "]"
        return f"𝒩(\n    μ=({mu_str}),\n    σ^2=(\n{var_str}\n    )\n)"

    def update(self, x: dict[str, float], w: float = 1.0) -> None:
        self._var.update(x, w)

    def revert(self, x: dict[str, float], w: float = 1.0) -> None:
        self._var.revert(x, w)

    def __call__(self, x: dict[str, float]) -> float:
        """PDF(x) method."""
        x_ = [x[i] for i in self.mu]
        _, cov = self._covariance_array()
        if cov.size:
            try:
                pdf_ = multivariate_normal([*self.mu.values()], cov).pdf(x_)
                return float(pdf_)
            # TODO: validate occurrence of ValueError
            # The input matrix must be symmetric positive semidefinite.
            except ValueError:  # pragma: no cover
                return 0.0
            # TODO: validate occurrence of OverflowError
            except OverflowError:  # pragma: no cover
                return 0.0
        return 0.0  # pragma: no cover

    def cdf(self, x: dict[str, float]) -> float:
        x_ = [x[i] for i in self.mu]
        _, cov = self._covariance_array()
        cdf_ = multivariate_normal(
            list(self.mu.values()),
            cov,
            allow_singular=True,
        ).cdf(x_)
        return float(cdf_)

    def sample(self) -> dict[str, float]:
        _, cov = self._covariance_array()
        sample_ = map(
            float,
            multivariate_normal([*self.mu.values()], cov, seed=self._rng.randint(0, 2**10)).rvs(),
        )
        return dict(zip(self.mu.keys(), sample_))

    @property
    def mode(self) -> dict[typing.Any, float]:
        return self.mu

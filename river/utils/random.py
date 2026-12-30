from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

__all__ = ["poisson", "exponential"]


def poisson(rate: float, rng: random.Random | Any = random) -> int:
    """Sample a random value from a Poisson distribution.

    Parameters
    ----------
    rate
    rng

    References
    ----------
    [^1]: [Wikipedia article](https://en.wikipedia.org/wiki/Poisson_distribution#Random_variate_generation)

    """
    return _poisson_from_cutoff(math.exp(-rate), rng.random)


def _poisson_from_cutoff(cutoff: float, uniform: Callable[[], float]) -> int:
    product = 1.0
    count = -1
    while product > cutoff:
        count += 1
        product *= uniform()
    return count


def exponential(rate: float = 1.0, rng: random.Random | Any = random) -> float:
    """Sample a random value from a Poisson distribution.

    Parameters
    ----------
    rate
    rng

    References
    ----------
    [^1]: [Wikipedia article](https://en.wikipedia.org/wiki/Exponential_distribution#Random_variate_generation)

    """
    u = rng.random()

    # Retrieve the λ value from the rate (β): β = 1 / λ
    lmbda = 1.0 / rate
    return -math.log(1 - u) / lmbda

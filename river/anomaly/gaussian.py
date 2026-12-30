from __future__ import annotations

from river import base, proba, utils


class GaussianScorer(base.SupervisedAnomalyDetector[float]):
    r"""Univariate Gaussian anomaly detector.

    This is a supervised anomaly detector. It fits a Gaussian distribution to the target values.
    The anomaly score is then computed as so:

    $$score = 2 \mid CDF(y) - 0.5 \mid$$

    This makes it so that the anomaly score is between 0 and 1.

    Parameters
    ----------
    window_size
        Set this to fit the Gaussian distribution over a window of recent values.
    grace_period
        Number of samples before which a 0 is always returned. This is handy because the Gaussian
        distribution needs time to stabilize, and will likely produce overly high anomaly score
        for the first samples.

    Examples
    --------
    >>> import random
    >>> from river import anomaly

    >>> rng = random.Random(42)
    >>> detector = anomaly.GaussianScorer()

    >>> for y in (rng.gauss(0, 1) for _ in range(100)):
    ...     detector.learn_one(None, y)

    >>> detector.score_one(None, -3)
    0.999477...

    >>> detector.score_one(None, 3)
    0.999153...

    >>> detector.score_one(None, 0)
    0.052665...

    >>> detector.score_one(None, 0.5)
    0.383717...

    """

    def __init__(self, window_size: int | None = None, grace_period: int = 100) -> None:
        self.window_size = window_size
        self.gaussian: proba.Gaussian | utils.Rolling[proba.Gaussian] = (
            utils.Rolling(proba.Gaussian, window_size=window_size)
            if window_size
            else proba.Gaussian()
        )
        self.grace_period = grace_period

    def learn_one(self, x: dict[base.typing.FeatureName, object] | None, y: float) -> None:
        self.gaussian.update(y)

    def score_one(self, x: dict[base.typing.FeatureName, object] | None, y: float) -> float:
        gaussian = self.gaussian.obj if isinstance(self.gaussian, utils.Rolling) else self.gaussian
        if gaussian.n_samples < self.grace_period:
            return 0
        return 2 * abs(gaussian.cdf(y) - 0.5)

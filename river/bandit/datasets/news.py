from __future__ import annotations

import pathlib
from collections.abc import Iterator

from river import datasets
from river.bandit.base import ArmID, Context

from .base import BanditDataset, BanditSample


class NewsArticles(datasets.base.RemoteDataset[BanditSample], BanditDataset):
    """News articles bandit dataset.

    This is a personalization dataset. It contains 10000 observations. There are 10 arms, and the
    reward is binary. There are 100 features, which turns this into a contextual bandit problem.

    Examples
    --------
    >>> from river import bandit

    >>> dataset = bandit.datasets.NewsArticles()
    >>> context, arm, reward = next(iter(dataset))

    >>> len(context)
    100

    >>> arm, reward
    (2, False)

    References
    ----------
    [^1]: [Machine Learning for Personalization homework](http://www.cs.columbia.edu/~jebara/6998/hw2.pdf)
    [^2]: [Contextual Bandits Analysis of LinUCB Disjoint Algorithm with Dataset](https://kfoofw.github.io/contextual-bandits-linear-ucb-disjoint/)

    """

    def __init__(self) -> None:
        super().__init__(  # type: ignore[call-arg]
            url="http://www.cs.columbia.edu/~jebara/6998/dataset.txt",
            size=2_149_159,
            filename="dataset.txt",
            unpack=False,
            directory=pathlib.Path(__file__).parent,
            n_features=100,
            n_samples=10_000,
        )

    @property
    def arms(self) -> list[ArmID]:
        return list(range(1, 11))

    def _iter(self) -> Iterator[BanditSample]:
        with open(self.path) as f:
            for line in f:
                arm, reward, *features = line.strip().split(" ")
                context: Context = {i: float(value) for i, value in enumerate(features)}
                yield context, int(arm), reward == "1"

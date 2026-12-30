from __future__ import annotations

from river import anomaly


def test_missing_features():
    """Checks that HalfSpaceTrees works even if a feature is missing.

    >>> import random
    >>> from river import anomaly
    >>> from river import compose
    >>> from river import datasets
    >>> from river import metrics
    >>> from river import preprocessing

    >>> model = compose.Pipeline(
    ...     preprocessing.MinMaxScaler(),
    ...     anomaly.HalfSpaceTrees(seed=42)
    ... )

    >>> auc = metrics.ROCAUC()

    >>> features = list(next(iter(datasets.CreditCard()))[0].keys())
    >>> random.seed(42)

    >>> for x, y in datasets.CreditCard().take(8000):
    ...     del x[random.choice(features)]
    ...     score = model.score_one(x)
    ...     model.learn_one(x, y)
    ...     auc.update(y, score)

    >>> auc
    ROCAUC: 90.92%

    """


def test_zero_height_tree_learns() -> None:
    model = anomaly.HalfSpaceTrees(n_trees=1, height=0, window_size=2, seed=42)
    x = {"a": 0.5}

    model.learn_one(x)
    model.learn_one(x)

    assert model.trees[0].r_mass == 2
    assert model.score_one(x) == 0.0

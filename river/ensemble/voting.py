from __future__ import annotations

import collections
from collections.abc import Iterator
from typing import Any

from river import base, linear_model, naive_bayes, tree
from river.base.typing import ClfTarget, FeatureName


class VotingClassifier(base.Classifier, base.Ensemble[base.Classifier]):
    """Voting classifier.

    A classification is made by aggregating the predictions of each model in the ensemble. The
    probabilities for each class are summed up if `use_probabilities` is set to `True`. If not,
    the probabilities are ignored and each prediction is weighted the same. In this case, it's
    important that you use an odd number of classifiers. A random class will be picked if the
    number of classifiers is even.

    Parameters
    ----------
    models
        The classifiers.
    use_probabilities
        Whether or to weight each prediction with its associated probability.

    Examples
    --------
    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import naive_bayes
    >>> from river import preprocessing
    >>> from river import tree

    >>> dataset = datasets.Phishing()

    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     ensemble.VotingClassifier([
    ...         linear_model.LogisticRegression(),
    ...         tree.HoeffdingTreeClassifier(),
    ...         naive_bayes.GaussianNB()
    ...     ])
    ... )

    >>> metric = metrics.F1()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    F1: 87.04%

    """

    def __init__(self, models: list[base.Classifier], use_probabilities: bool = True) -> None:
        super().__init__(models)
        self.use_probabilities = use_probabilities

    @property
    def _multiclass(self) -> bool:
        return all(model._multiclass for model in self)

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget) -> None:
        for model in self:
            model.learn_one(x, y)

    def predict_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> ClfTarget | None:
        votes: collections.defaultdict[ClfTarget | None, float] = collections.defaultdict(float)
        for model in self:
            if self.use_probabilities:
                for label, probability in model.predict_proba_one(x, **kwargs).items():
                    votes[label] += probability
            else:
                votes[model.predict_one(x, **kwargs)] += 1
        return max(votes, key=votes.__getitem__, default=None)

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        yield {
            "models": [
                linear_model.LogisticRegression(),
                tree.HoeffdingTreeClassifier(),
                naive_bayes.GaussianNB(),
            ]
        }

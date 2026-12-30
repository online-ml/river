from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from river import base, compose, linear_model, naive_bayes, tree
from river.base.typing import ClfTarget, FeatureName

from ._votes import add_votes


class VotingClassifier(base.Classifier, base.Ensemble[base.Classifier | compose.Pipeline]):
    """Voting classifier.

    With `use_probabilities=True`, `predict_proba_one` returns the normalized sum of the
    member classifiers' probability distributions. Each member must implement
    `predict_proba_one`. With `use_probabilities=False`, each member votes for its predicted
    label and `predict_proba_one` raises `NotImplementedError`.

    Parameters
    ----------
    models
        The classifiers.
    use_probabilities
        Whether to aggregate probability distributions. Set to `False` to count class votes.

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

    def __init__(
        self, models: Iterable[base.Classifier | compose.Pipeline], use_probabilities: bool = True
    ) -> None:
        super().__init__(models)
        self.use_probabilities = use_probabilities

    @property
    def _multiclass(self) -> bool:
        return all(model._multiclass for model in self)

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget) -> None:
        for model in self:
            model.learn_one(x, y)

    def _sum_probabilities(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> dict[ClfTarget, float]:
        votes: dict[ClfTarget, float] = {}
        for model in self:
            add_votes(votes, model.predict_proba_one(x, **kwargs).items())
        return votes

    def predict_proba_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> dict[ClfTarget, float]:
        if not self.use_probabilities:
            raise NotImplementedError("predict_proba_one requires use_probabilities=True")

        votes = self._sum_probabilities(x, **kwargs)
        total = sum(votes.values())
        return {label: weight / total for label, weight in votes.items()} if total else {}

    def predict_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> ClfTarget | None:
        if self.use_probabilities:
            probabilities = self._sum_probabilities(x, **kwargs)
            return max(probabilities, key=probabilities.__getitem__) if probabilities else None

        votes: dict[ClfTarget | None, int] = {}
        for model in self:
            label = model.predict_one(x, **kwargs)
            votes[label] = votes.get(label, 0) + 1
        return max(votes, key=votes.__getitem__) if votes else None

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        for use_probabilities in (True, False):
            yield {
                "models": [
                    linear_model.LogisticRegression(),
                    tree.HoeffdingTreeClassifier(),
                    naive_bayes.GaussianNB(),
                ],
                "use_probabilities": use_probabilities,
            }

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from river import base, compose, linear_model, naive_bayes, tree
from river.base.typing import ClfTarget, FeatureName

__all__ = ["StackingClassifier"]


class StackingClassifier(base.Ensemble[base.Classifier | compose.Pipeline], base.Classifier):
    """Stacking for binary classification.

    Parameters
    ----------
    models
    meta_classifier
    include_features
        Indicates whether or not the original features should be provided to the meta-model along
        with the predictions from each model.

    Examples
    --------
    >>> from river import compose
    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model as lm
    >>> from river import metrics
    >>> from river import preprocessing as pp

    >>> dataset = datasets.Phishing()

    >>> model = compose.Pipeline(
    ...     ('scale', pp.StandardScaler()),
    ...     ('stack', ensemble.StackingClassifier(
    ...         [
    ...             lm.LogisticRegression(),
    ...             lm.PAClassifier(mode=1, C=0.01),
    ...             lm.PAClassifier(mode=2, C=0.01),
    ...         ],
    ...         meta_classifier=lm.LogisticRegression()
    ...     ))
    ... )

    >>> metric = metrics.F1()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    F1: 88.14%

    References
    ----------
    [^1]: [A Kaggler's Guide to Model Stacking in Practice](http://blog.kaggle.com/2016/12/27/a-kagglers-guide-to-model-stacking-in-practice/)

    """

    def __init__(
        self,
        models: Iterable[base.Classifier | compose.Pipeline],
        meta_classifier: base.Classifier,
        include_features: bool = True,
    ) -> None:
        super().__init__(models)
        self.meta_classifier = meta_classifier
        self.include_features = include_features

    @property
    def _multiclass(self) -> bool:
        return self.meta_classifier._multiclass

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget) -> None:
        # Ask each model to make a prediction and then update it
        oof: dict[FeatureName, Any] = {}
        for i, clf in enumerate(self):
            for k, p in clf.predict_proba_one(x).items():
                oof[f"oof_{i}_{k}"] = p
            clf.learn_one(x, y)

        # Optionally, add the base features
        if self.include_features:
            oof.update(x)

        # Update the meta-classifier using the predictions from the base classifiers
        self.meta_classifier.learn_one(oof, y)

    def predict_proba_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> dict[ClfTarget, float]:
        oof: dict[FeatureName, Any] = {
            f"oof_{i}_{k}": p
            for i, clf in enumerate(self)
            for k, p in clf.predict_proba_one(x, **kwargs).items()
        }

        if self.include_features:
            oof.update(x)

        return self.meta_classifier.predict_proba_one(oof, **kwargs)

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        for include_features in (True, False):
            yield {
                "models": [
                    linear_model.LogisticRegression(),
                    tree.HoeffdingTreeClassifier(),
                    naive_bayes.GaussianNB(),
                ],
                "meta_classifier": linear_model.LogisticRegression(),
                "include_features": include_features,
            }

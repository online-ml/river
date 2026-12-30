from __future__ import annotations

import abc
import random
from typing import Any

from river import base, compose
from river.base.typing import ClfTarget, FeatureName
from river.compose._routing import method_params, route

__all__ = ["ActiveLearningClassifier"]


class ActiveLearningClassifier(base.Wrapper[base.Classifier | compose.Pipeline], base.Classifier):
    """Base class for active learning classifiers.

    Parameters
    ----------
    classifier
        The classifier to wrap.
    seed
        Random number generator seed for reproducibility.

    """

    def __init__(
        self, classifier: base.Classifier | compose.Pipeline, seed: int | None = None
    ) -> None:
        self.classifier = classifier
        self.seed = seed
        self._rng = random.Random(seed)

    @property
    def _wrapped_model(self) -> base.Classifier | compose.Pipeline:
        return self.classifier

    @abc.abstractmethod
    def _ask_for_label(self, x: dict[FeatureName, Any], y_pred: dict[ClfTarget, float]) -> bool: ...

    def predict_proba_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> dict[ClfTarget, float]:
        classifier = self.classifier
        if kwargs:
            return classifier.predict_proba_one(x, **kwargs)
        return classifier.predict_proba_one(x)

    def query_proba_one(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> tuple[dict[ClfTarget, float], bool]:
        """Predict the probability of each label for `x` and indicate whether a label is needed.

        Parameters
        ----------
        x
            A dictionary of features.

        Returns
        -------
        A dictionary that associates a probability which each label.
        A boolean indicating whether a label is needed.

        """
        probabilities = self.predict_proba_one(x, **kwargs) if kwargs else self.predict_proba_one(x)
        return probabilities, self._ask_for_label(x, probabilities)

    def query_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> tuple[ClfTarget | None, bool]:
        """Predict the label of `x` and indicate whether a label is needed.

        Parameters
        ----------
        x
            A dictionary of features.

        Returns
        -------
        The predicted label.
        A boolean indicating whether a label is needed.

        """
        y_pred, ask_for_label = (
            self.query_proba_one(x, **kwargs) if kwargs else self.query_proba_one(x)
        )
        if y_pred:
            return max(y_pred, key=y_pred.__getitem__), ask_for_label
        return None, ask_for_label

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget, **kwargs: Any) -> None:
        classifier = self.classifier
        if kwargs:
            classifier.learn_one(x, y, **route(method_params(classifier, "learn_one"), kwargs))
        else:
            classifier.learn_one(x, y)

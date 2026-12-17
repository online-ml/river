from __future__ import annotations

import abc
import random
from typing import TYPE_CHECKING, Any

from river import base
from river.base.typing import ClfTarget, FeatureName

__all__ = ["ActiveLearningClassifier"]

if TYPE_CHECKING:
    from river.compose import Pipeline

    _WrappedClassifier = base.Classifier | Pipeline
    _ActiveLearningBase = base.Estimator
else:
    _ActiveLearningBase = base.Classifier


class ActiveLearningClassifier(base.Wrapper["_WrappedClassifier"], _ActiveLearningBase):
    """Base class for active learning classifiers.

    Parameters
    ----------
    classifier
        The classifier to wrap.
    seed
        Random number generator seed for reproducibility.

    """

    def __init__(self, classifier: _WrappedClassifier, seed: int | None = None) -> None:
        self.classifier = classifier
        self.seed = seed
        self._rng = random.Random(seed)

    @property
    def _wrapped_model(self) -> _WrappedClassifier:
        return self.classifier

    @abc.abstractmethod
    def _ask_for_label(self, x: dict[FeatureName, Any], y_pred: dict[ClfTarget, float]) -> bool: ...

    def predict_proba_one(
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
        y_pred = self.classifier.predict_proba_one(x, **kwargs)
        return y_pred, self._ask_for_label(x, y_pred)

    def predict_one(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> tuple[ClfTarget | dict[ClfTarget, float], bool]:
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
        y_pred, ask_for_label = self.predict_proba_one(x, **kwargs)
        if y_pred:
            return max(y_pred, key=y_pred.__getitem__), ask_for_label
        return y_pred, ask_for_label

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget, **kwargs: Any) -> None:
        self.classifier.learn_one(x, y)

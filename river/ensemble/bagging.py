from __future__ import annotations

import statistics
import typing
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar

from river import base, compose, drift, linear_model, utils
from river.base.typing import ClfTarget, FeatureName, Learner

from ._votes import add_votes

__all__ = [
    "BaggingClassifier",
    "BaggingRegressor",
    "ADWINBaggingClassifier",
    "LeveragingBaggingClassifier",
]


_Model = TypeVar("_Model", bound=base.Estimator)
_Target = TypeVar("_Target")


class BaseBagging(base.WrapperEnsemble[_Model]):
    def _learn_members(
        self,
        members: Iterable[Learner[_Target]],
        x: dict[FeatureName, Any],
        y: _Target,
        kwargs: dict[str, Any],
    ) -> None:
        for model in members:
            for _ in range(utils.random.poisson(1, self._rng)):
                model.learn_one(x, y, **kwargs)


class BaggingClassifier(BaseBagging[base.Classifier | compose.Pipeline], base.Classifier):
    """Online bootstrap aggregation for classification.

    For each incoming observation, each model's `learn_one` method is called `k` times where
    `k` is sampled from a Poisson distribution of parameter 1. `k` thus has a 36% chance of
    being equal to 0, a 36% chance of being equal to 1, an 18% chance of being equal to 2, a 6%
    chance of being equal to 3, a 1% chance of being equal to 4, etc. You can do
    `scipy.stats.utils.random.poisson(1).pmf(k)` to obtain more detailed values.

    Parameters
    ----------
    model
        The classifier to bag.
    n_models
        The number of models in the ensemble.
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    In the following example three logistic regressions are bagged together. The performance is
    slightly better than when using a single logistic regression.

    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import optim
    >>> from river import preprocessing

    >>> dataset = datasets.Phishing()

    >>> model = ensemble.BaggingClassifier(
    ...     model=(
    ...         preprocessing.StandardScaler() |
    ...         linear_model.LogisticRegression()
    ...     ),
    ...     n_models=3,
    ...     seed=42
    ... )

    >>> metric = metrics.F1()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    F1: 87.65%

    >>> print(model)
    BaggingClassifier(StandardScaler | LogisticRegression)

    References
    ----------
    [^1]: [Oza, N.C., 2005, October. Online bagging and boosting. In 2005 IEEE international conference on systems, man and cybernetics (Vol. 3, pp. 2340-2345). Ieee.](https://ti.arc.nasa.gov/m/profile/oza/files/ozru01a.pdf)

    """

    def __init__(
        self, model: base.Classifier | compose.Pipeline, n_models: int = 10, seed: int | None = None
    ) -> None:
        super().__init__(model, n_models, seed)

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        yield {"model": linear_model.LogisticRegression()}

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget, **kwargs: Any) -> None:
        self._learn_members(self, x, y, kwargs)

    def predict_proba_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> dict[ClfTarget, float]:
        """Averages the predictions of each classifier."""
        y_pred: dict[ClfTarget, float] = {}
        for classifier in self:
            add_votes(y_pred, classifier.predict_proba_one(x, **kwargs).items())

        total = sum(y_pred.values())
        if total > 0:
            return {label: proba / total for label, proba in y_pred.items()}
        return y_pred


class BaggingRegressor(BaseBagging[base.Regressor | compose.Pipeline], base.Regressor):
    """Online bootstrap aggregation for regression.

    For each incoming observation, each model's `learn_one` method is called `k` times where
    `k` is sampled from a Poisson distribution of parameter 1. `k` thus has a 36% chance of
    being equal to 0, a 36% chance of being equal to 1, an 18% chance of being equal to 2, a 6%
    chance of being equal to 3, a 1% chance of being equal to 4, etc. You can do
    `scipy.stats.utils.random.poisson(1).pmf(k)` for more detailed values.

    Parameters
    ----------
    model
        The regressor to bag.
    n_models
        The number of models in the ensemble.
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    In the following example three logistic regressions are bagged together. The performance is
    slightly better than when using a single logistic regression.

    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import optim
    >>> from river import preprocessing

    >>> dataset = datasets.TrumpApproval()

    >>> model = preprocessing.StandardScaler()
    >>> model |= ensemble.BaggingRegressor(
    ...     model=linear_model.LinearRegression(intercept_lr=0.1),
    ...     n_models=3,
    ...     seed=42
    ... )

    >>> metric = metrics.MAE()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    MAE: 0.677586

    References
    ----------
    [^1]: [Oza, N.C., 2005, October. Online bagging and boosting. In 2005 IEEE international conference on systems, man and cybernetics (Vol. 3, pp. 2340-2345). Ieee.](https://ti.arc.nasa.gov/m/profile/oza/files/ozru01a.pdf)

    """

    def __init__(
        self, model: base.Regressor | compose.Pipeline, n_models: int = 10, seed: int | None = None
    ) -> None:
        super().__init__(model, n_models, seed)

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        yield {"model": linear_model.LinearRegression()}

    def learn_one(self, x: dict[FeatureName, Any], y: float, **kwargs: Any) -> None:
        self._learn_members(self, x, y, kwargs)

    def predict_one(self, x: dict[FeatureName, Any], **kwargs: Any) -> float:
        """Averages the predictions of each regressor."""
        return statistics.mean(regressor.predict_one(x, **kwargs) for regressor in self)


class ADWINBaggingClassifier(BaggingClassifier):
    """ADWIN Bagging classifier.

    ADWIN Bagging [^1] is the online bagging method of Oza and Russell [^2]
    with the addition of the `ADWIN` algorithm as a change detector. If concept
    drift is detected, the worst member of the ensemble (based on the error
    estimation by ADWIN) is replaced by a new (empty) classifier.

    Parameters
    ----------
    model
        The classifier to bag.
    n_models
        The number of models in the ensemble.
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import optim
    >>> from river import preprocessing

    >>> dataset = datasets.Phishing()

    >>> model = ensemble.ADWINBaggingClassifier(
    ...     model=(
    ...         preprocessing.StandardScaler() |
    ...         linear_model.LogisticRegression()
    ...     ),
    ...     n_models=3,
    ...     seed=42
    ... )

    >>> metric = metrics.F1()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    F1: 87.65%

    References
    ----------
    [^1]: Albert Bifet, Geoff Holmes, Bernhard Pfahringer, Richard Kirkby,
    and Ricard Gavaldà. "New ensemble methods for evolving data streams."
    In 15th ACM SIGKDD International Conference on Knowledge Discovery and
    Data Mining, 2009.

    [^2]: Oza, N., Russell, S. "Online bagging and boosting."
    In: Artificial Intelligence and Statistics 2001, pp. 105–112.
    Morgan Kaufmann, 2001.

    """

    def __init__(
        self, model: base.Classifier | compose.Pipeline, n_models: int = 10, seed: int | None = None
    ) -> None:
        super().__init__(model=model, n_models=n_models, seed=seed)
        self._drift_detectors = [drift.ADWIN() for _ in range(self.n_models)]

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget, **kwargs: Any) -> None:
        change_detected = False
        for i, model in enumerate(self):
            for _ in range(utils.random.poisson(1, self._rng)):
                model.learn_one(x, y, **kwargs)

            y_pred = model.predict_one(x)
            error_estimation = self._drift_detectors[i].estimation
            self._drift_detectors[i].update(int(y_pred == y))
            if self._drift_detectors[i].drift_detected:
                if self._drift_detectors[i].estimation > error_estimation:
                    change_detected = True

        if change_detected:
            max_error_idx = max(
                range(len(self._drift_detectors)),
                key=lambda j: self._drift_detectors[j].estimation,
            )
            self.models[max_error_idx] = self.model.clone()
            self._drift_detectors[max_error_idx] = drift.ADWIN()


class LeveragingBaggingClassifier(BaggingClassifier):
    """Leveraging Bagging ensemble classifier.

    Leveraging Bagging [^1] is an improvement over the Oza Bagging algorithm.
    The bagging performance is leveraged by increasing the re-sampling.
    It uses a poisson distribution to simulate the re-sampling process.
    To increase re-sampling it uses a higher `w` value of the Poisson
    distribution (agerage number of events), 6 by default, increasing the
    input space diversity, by attributing a different range of weights to the
    data samples.

    To deal with concept drift, Leveraging Bagging uses the ADWIN algorithm to
    monitor the performance of each member of the enemble If concept drift is
    detected, the worst member of the ensemble (based on the error estimation
    by ADWIN) is replaced by a new (empty) classifier.

    Parameters
    ----------
    model
        The classifier to bag.
    n_models
        The number of models in the ensemble.
    w
        Indicates the average number of events. This is the lambda parameter
        of the Poisson distribution used to compute the re-sampling weight.
    adwin_delta
        The delta parameter for the ADWIN change detector.
    bagging_method
        The bagging method to use. Can be one of the following:<br/>
        * 'bag' - Leveraging Bagging using ADWIN.<br/>
        * 'me' - Assigns $weight=1$ if sample is misclassified,
          otherwise $weight=error/(1-error)$.<br/>
        * 'half' - Use resampling without replacement for half of the instances.<br/>
        * 'wt' - Resample without taking out all instances.<br/>
        * 'subag' - Resampling without replacement.<br/>
    seed
        Random number generator seed for reproducibility.

    Examples
    --------
    >>> from river import datasets
    >>> from river import ensemble
    >>> from river import evaluate
    >>> from river import linear_model
    >>> from river import metrics
    >>> from river import optim
    >>> from river import preprocessing

    >>> dataset = datasets.Phishing()

    >>> model = ensemble.LeveragingBaggingClassifier(
    ...     model=(
    ...         preprocessing.StandardScaler() |
    ...         linear_model.LogisticRegression()
    ...     ),
    ...     n_models=3,
    ...     seed=42
    ... )

    >>> metric = metrics.F1()

    >>> evaluate.progressive_val_score(dataset, model, metric)
    F1: 88.55%

    References
    ----------
    [^1]: Bifet, A., Holmes, G., & Pfahringer, B. (2010). Leveraging Bagging for Evolving Data Streams. In Joint European conference on machine learning and knowledge discovery in databases (pp. 135-150). Springer, Berlin, Heidelberg.

    """

    _BAGGING_METHODS = ("bag", "me", "half", "wt", "subag")

    def __init__(
        self,
        model: base.Classifier | compose.Pipeline,
        n_models: int = 10,
        w: float = 6,
        adwin_delta: float = 0.002,
        bagging_method: str = "bag",
        seed: int | None = None,
    ) -> None:
        super().__init__(model=model, n_models=n_models, seed=seed)
        self.n_detected_changes = 0
        self.w = w
        self.adwin_delta = adwin_delta
        self.bagging_method = bagging_method
        self._drift_detectors = [drift.ADWIN(delta=self.adwin_delta) for _ in range(self.n_models)]

        self._bagging_fct: Callable[[dict[FeatureName, Any], ClfTarget, int], int]
        # Set bagging function
        if bagging_method == "bag":
            self._bagging_fct = self._leveraging_bag
        elif bagging_method == "me":
            self._bagging_fct = self._leveraging_bag_me
        elif bagging_method == "half":
            self._bagging_fct = self._leveraging_bag_half
        elif bagging_method == "wt":
            self._bagging_fct = self._leveraging_bag_wt
        elif bagging_method == "subag":
            self._bagging_fct = self._leveraging_subag
        else:
            raise ValueError(
                f"Invalid bagging_method: {bagging_method}\nValid options: {self._BAGGING_METHODS}"
            )

    def _leveraging_bag(self, x: dict[FeatureName, Any], y: ClfTarget, model_idx: int) -> int:
        # Leveraging bagging
        return utils.random.poisson(self.w, self._rng)

    def _leveraging_bag_me(self, x: dict[FeatureName, Any], y: ClfTarget, model_idx: int) -> int:
        # Miss-classification error using weight=1 if misclassified.
        # Otherwise using weight=error/(1-error)
        error = self._drift_detectors[model_idx].estimation
        y_pred = self.models[model_idx].predict_one(x)
        if y_pred != y:
            k = 1
        elif error != 1.0 and self._rng.random() < (error / (1.0 - error)):
            k = 1
        else:
            k = 0
        return k

    def _leveraging_bag_half(self, x: dict[FeatureName, Any], y: ClfTarget, model_idx: int) -> int:
        # Resampling without replacement for half of the instances
        return int(not self._rng.randrange(2))

    def _leveraging_bag_wt(self, x: dict[FeatureName, Any], y: ClfTarget, model_idx: int) -> int:
        # Resampling without taking out all instances
        return 1 + utils.random.poisson(1, self._rng)

    def _leveraging_subag(self, x: dict[FeatureName, Any], y: ClfTarget, model_idx: int) -> int:
        # Subagging using resampling without replacement
        return int(utils.random.poisson(1, self._rng) > 0)

    def learn_one(self, x: dict[FeatureName, Any], y: ClfTarget, **kwargs: Any) -> None:
        change_detected = False
        for i, model in enumerate(self):
            k = self._bagging_fct(x, y, i)

            for _ in range(k):
                model.learn_one(x, y, **kwargs)

            y_pred = self[i].predict_one(x)
            if y_pred is not None:
                incorrectly_classifies = int(y_pred != y)
                error = self._drift_detectors[i].estimation
                self._drift_detectors[i].update(incorrectly_classifies)
                if self._drift_detectors[i].drift_detected:
                    if self._drift_detectors[i].estimation > error:
                        change_detected = True

        if change_detected:
            self.n_detected_changes += 1
            max_error_idx = max(
                range(len(self._drift_detectors)),
                key=lambda j: self._drift_detectors[j].estimation,
            )
            self[max_error_idx] = self.model.clone()
            self._drift_detectors[max_error_idx] = drift.ADWIN(delta=self.adwin_delta)

    @property
    def bagging_methods(self) -> tuple[str, ...]:
        """Valid bagging_method options."""
        return self._BAGGING_METHODS

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        for method in cls._BAGGING_METHODS:
            yield {
                "model": linear_model.LogisticRegression(),
                "n_models": 3,
                "seed": 42,
                "bagging_method": method,
            }

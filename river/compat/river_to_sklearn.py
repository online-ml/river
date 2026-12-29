from __future__ import annotations

import copy
import typing

import numpy as np
from sklearn import base as sklearn_base
from sklearn import pipeline, preprocessing, utils
from sklearn.utils.validation import validate_data

from river import base, compose, stream
from river.base.typing import ClfTarget, Stream
from river.utils.pandas import PANDAS_INSTALLED

if typing.TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray
    from sklearn.utils._tags import Tags

__all__ = [
    "convert_river_to_sklearn",
    "River2SKLRegressor",
    "River2SKLClassifier",
    "River2SKLClusterer",
    "River2SKLTransformer",
]


_Estimator = typing.TypeVar("_Estimator", bound=base.Estimator)


class _StreamMethod(typing.Protocol):
    def __call__(self, X: typing.Any, y: typing.Any = None, /) -> Stream: ...


if typing.TYPE_CHECKING:

    class _RegressorMixin: ...

    class _ClassifierMixin: ...

    class _TransformerMixin: ...

    class _ClusterMixin: ...

    _BaseEstimator = object

else:
    _BaseEstimator = sklearn_base.BaseEstimator
    _RegressorMixin = sklearn_base.RegressorMixin
    _ClassifierMixin = sklearn_base.ClassifierMixin
    _TransformerMixin = sklearn_base.TransformerMixin
    _ClusterMixin = sklearn_base.ClusterMixin


# Define a streaming method for each kind of batch input
STREAM_METHODS: dict[type, _StreamMethod] = {np.ndarray: stream.iter_array}

if PANDAS_INSTALLED:
    import pandas as pd

    STREAM_METHODS[pd.DataFrame] = stream.iter_frame

# Params passed to sklearn.utils.check_X_y and sklearn.utils.check_array
SKLEARN_INPUT_X_PARAMS = {
    "accept_sparse": False,
    "accept_large_sparse": True,
    "dtype": "numeric",
    "order": None,
    "copy": False,
    "ensure_all_finite": True,
    "ensure_2d": True,
    "allow_nd": False,
    "ensure_min_samples": 1,
    "ensure_min_features": 1,
}

# Params passed to sklearn.utils.check_X_y in addition to SKLEARN_INPUT_X_PARAMS
SKLEARN_INPUT_Y_PARAMS = {"multi_output": False, "y_numeric": False}


def convert_river_to_sklearn(
    estimator: base.Estimator,
) -> (
    River2SKLClassifier
    | River2SKLClusterer
    | River2SKLRegressor
    | River2SKLTransformer
    | pipeline.Pipeline
):
    """Wrap a river estimator to make it compatible with scikit-learn.

    Parameters
    ----------
    estimator

    """
    if isinstance(estimator, compose.Pipeline):
        return pipeline.Pipeline(
            [
                (name, convert_river_to_sklearn(step))
                for name, step in estimator.steps.items()
                if step is not None
            ]
        )

    wrapped: River2SKLClassifier | River2SKLClusterer | River2SKLRegressor | River2SKLTransformer
    if isinstance(estimator, base.Classifier):
        wrapped = River2SKLClassifier(estimator)
    elif isinstance(estimator, base.Clusterer):
        wrapped = River2SKLClusterer(estimator)
    elif isinstance(estimator, base.Regressor):
        wrapped = River2SKLRegressor(estimator)
    elif isinstance(estimator, base.Transformer):
        wrapped = River2SKLTransformer(estimator)
    else:
        raise ValueError("Couldn't find an appropriate wrapper")

    wrapped._copy_estimator()
    return wrapped


class River2SKLBase(base.Wrapper[_Estimator], _BaseEstimator):
    """Base class for the compatibility layers.

    This class is just here for house-keeping.
    """

    river_estimator: _Estimator
    instance_: _Estimator

    def _copy_estimator(self) -> None:
        self.instance_ = copy.deepcopy(self.river_estimator)

    @property
    def _wrapped_model(self) -> _Estimator:
        return self.river_estimator

    _required_parameters = ["river_estimator"]


class River2SKLRegressor(_RegressorMixin, River2SKLBase[base.Regressor]):
    """Compatibility layer from River to scikit-learn for regression.

    Parameters
    ----------
    river_estimator

    """

    def __init__(self, river_estimator: base.Regressor) -> None:
        self.river_estimator = river_estimator

    def _partial_fit(self, X: ArrayLike, y: ArrayLike | None, reset: bool = False) -> typing.Self:
        # Check the inputs
        X, y = validate_data(
            self, X, y, reset=reset, **SKLEARN_INPUT_X_PARAMS, **SKLEARN_INPUT_Y_PARAMS
        )

        # scikit-learn's convention is that fit shouldn't mutate the input parameters; we have to
        # deep copy the provided estimator in order to respect this convention
        if not hasattr(self, "instance_"):
            self._copy_estimator()

        # Call learn_one for each observation
        for x, yi in STREAM_METHODS[type(X)](X, y):
            self.instance_.learn_one(x, yi)

        return self

    def fit(self, X: ArrayLike, y: ArrayLike) -> typing.Self:
        """Fits to an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Reset the state if already fitted
        self.__dict__.pop("instance_", None)

        # Fit with one pass of the dataset
        return self._partial_fit(X, y, reset=True)

    def partial_fit(self, X: ArrayLike, y: ArrayLike) -> typing.Self:
        """Fits incrementally on a portion of a dataset.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Fit with one pass of the dataset portion
        return self._partial_fit(X, y, reset=not hasattr(self, "n_features_in_"))

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predicts the target of an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).

        Returns
        -------
        Predicted target values for each row of `X`.

        """
        # Check the fit method has been called
        utils.validation.check_is_fitted(self, attributes="instance_")

        # Check the input
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=False, **SKLEARN_INPUT_X_PARAMS)

        # Make a prediction for each observation
        y_pred = np.empty(shape=len(X_valid))
        for i, (x, _) in enumerate(stream.iter_array(X_valid)):
            y_pred[i] = self.instance_.predict_one(x)

        return y_pred


class River2SKLClassifier(_ClassifierMixin, River2SKLBase[base.Classifier]):
    """Compatibility layer from River to scikit-learn for classification.

    Parameters
    ----------
    river_estimator

    """

    classes_: typing.Collection[ClfTarget]

    def __init__(self, river_estimator: base.Classifier) -> None:
        self.river_estimator = river_estimator

    def __sklearn_tags__(self) -> Tags:
        from sklearn.utils._tags import ClassifierTags

        tags = typing.cast("Tags", super().__sklearn_tags__())
        if tags.classifier_tags is None:
            tags.classifier_tags = ClassifierTags()
        tags.classifier_tags.multi_class = self.river_estimator._multiclass
        return tags

    def _partial_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        classes: typing.Collection[ClfTarget] | None,
        reset: bool = False,
    ) -> typing.Self:
        # Check the inputs
        X_valid: NDArray[typing.Any]
        y_valid: NDArray[typing.Any]
        X_valid, y_valid = validate_data(
            self, X, y, reset=reset, **SKLEARN_INPUT_X_PARAMS, **SKLEARN_INPUT_Y_PARAMS
        )

        # If first _partial_fit call, set the classes, else check consistency
        if not hasattr(self, "classes_"):
            if classes is None:
                classes = utils.multiclass.unique_labels(y_valid)
            self.classes_ = classes

        # Check the number of classes agrees with the type of classifier
        if not self.river_estimator._multiclass:
            from sklearn.utils.multiclass import type_of_target

            y_type = type_of_target(y_valid, input_name="y", raise_unknown=True)
            if y_type != "binary":
                raise ValueError(
                    f"Only binary classification is supported. The type of the target is {y_type}."
                )

        # Check the target
        utils.multiclass.check_classification_targets(y_valid)
        if set(y_valid) - set(self.classes_):
            raise ValueError("classes should include all valid labels that can be in y")

        # scikit-learn's convention is that fit shouldn't mutate the input parameters; we have to
        # deep copy the provided estimator in order to respect this convention
        if not hasattr(self, "instance_"):
            self._copy_estimator()

        # river's binary classifiers expects bools or 0/1 values
        if not self.river_estimator._multiclass:
            if not hasattr(self, "label_encoder_"):
                self.label_encoder_ = preprocessing.LabelEncoder().fit(self.classes_)
            y_valid = self.label_encoder_.transform(y_valid)

        # Call learn_one for each observation
        for x, yi in STREAM_METHODS[type(X_valid)](X_valid, y_valid):
            self.instance_.learn_one(x, yi)

        return self

    def fit(self, X: ArrayLike, y: ArrayLike) -> typing.Self:
        """Fits to an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Reset the state if already fitted
        for attr in ("classes_", "instance_", "label_encoder_"):
            self.__dict__.pop(attr, None)

        # Fit with one pass of the dataset
        return self._partial_fit(X, y, classes=None, reset=True)

    def partial_fit(
        self, X: ArrayLike, y: ArrayLike, classes: typing.Collection[ClfTarget] | None = None
    ) -> typing.Self:
        """Fits incrementally on a portion of a dataset.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.
        classes
            Classes across all calls to partial_fit. This argument is required for the first call
            to partial_fit and can be omitted in the subsequent calls. Note that y doesn't need to
            contain all labels in `classes`.

        Returns
        -------
        self

        """
        # Fit with one pass of the dataset portion
        return self._partial_fit(X, y, classes, reset=not hasattr(self, "n_features_in_"))

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predicts the target probability of an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).

        Returns
        -------
        Predicted target values for each row of `X`.

        """
        # Check the fit method has been called
        utils.validation.check_is_fitted(self, attributes="instance_")

        # Check the input
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=False, **SKLEARN_INPUT_X_PARAMS)

        # river's predictions have to converted to follow the scikit-learn conventions
        def reshape_probas(y_pred: dict[ClfTarget, float]) -> list[float]:
            return [y_pred.get(c, 0) for c in self.classes_]

        # Make a prediction for each observation
        y_pred = np.empty(shape=(len(X_valid), len(self.classes_)))
        for i, (x, _) in enumerate(stream.iter_array(X_valid)):
            y_pred[i] = reshape_probas(self.instance_.predict_proba_one(x))

        return y_pred

    def predict(self, X: ArrayLike) -> NDArray[typing.Any]:
        """Predicts the target of an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).

        Returns
        -------
        Predicted target values for each row of `X`.

        """
        # Check the fit method has been called
        utils.validation.check_is_fitted(self, attributes="instance_")

        # Check the input
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=False, **SKLEARN_INPUT_X_PARAMS)

        # Make a prediction for each observation
        predictions: list[ClfTarget | None] = [None] * len(X_valid)
        for i, (x, _) in enumerate(stream.iter_array(X_valid)):
            predictions[i] = self.instance_.predict_one(x)

        # Convert back to the expected labels if an encoder was necessary for binary classification
        y_pred: NDArray[typing.Any] = np.asarray(predictions)
        if hasattr(self, "label_encoder_"):
            y_pred = self.label_encoder_.inverse_transform(y_pred.astype(int))

        return y_pred


class River2SKLTransformer(_TransformerMixin, River2SKLBase[base.Transformer]):
    """Compatibility layer from River to scikit-learn for transformation.

    Parameters
    ----------
    river_estimator

    """

    def __init__(self, river_estimator: base.Transformer) -> None:
        self.river_estimator = river_estimator

    def _partial_fit(self, X: ArrayLike, y: ArrayLike | None, reset: bool = False) -> typing.Self:
        # Check the inputs
        if y is None:
            X = validate_data(self, X, reset=reset, **SKLEARN_INPUT_X_PARAMS)
        else:
            X, y = validate_data(
                self, X, y, reset=reset, **SKLEARN_INPUT_X_PARAMS, **SKLEARN_INPUT_Y_PARAMS
            )

        # scikit-learn's convention is that fit shouldn't mutate the input parameters; we have to
        # deep copy the provided estimator in order to respect this convention
        if not hasattr(self, "instance_"):
            self._copy_estimator()

        if not isinstance(self.instance_, base.typing.Learner):
            return self

        if self.instance_._supervised:
            for x, yi in STREAM_METHODS[type(X)](X, y):
                self.instance_.learn_one(x, yi)
        else:
            for x, _ in STREAM_METHODS[type(X)](X):
                typing.cast(base.typing.UnsupervisedLearner, self.instance_).learn_one(x)

        return self

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> typing.Self:
        """Fits to an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Reset the state if already fitted
        self.__dict__.pop("instance_", None)

        # Fit with one pass of the dataset
        return self._partial_fit(X, y, reset=True)

    def partial_fit(self, X: ArrayLike, y: ArrayLike | None = None) -> typing.Self:
        """Fits incrementally on a portion of a dataset.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Fit with one pass of the dataset
        return self._partial_fit(X, y, reset=not hasattr(self, "n_features_in_"))

    def transform(self, X: ArrayLike) -> NDArray[typing.Any]:
        """Predicts the target of an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features)

        Returns
        -------
        Transformed output.

        """
        # Check the fit method has been called
        utils.validation.check_is_fitted(self, attributes="instance_")

        # Check the input
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=False, **SKLEARN_INPUT_X_PARAMS)

        # Call predict_proba_one for each observation
        X_trans: list[list[typing.Any] | None] = [None] * len(X_valid)
        for i, (x, _) in enumerate(STREAM_METHODS[type(X_valid)](X_valid)):
            X_trans[i] = list(self.instance_.transform_one(x).values())

        return np.asarray(X_trans)


class River2SKLClusterer(_ClusterMixin, River2SKLBase[base.Clusterer]):
    """Compatibility layer from River to scikit-learn for clustering.

    Parameters
    ----------
    river_estimator

    """

    def __init__(self, river_estimator: base.Clusterer) -> None:
        self.river_estimator = river_estimator

    def _partial_fit(self, X: ArrayLike, y: ArrayLike | None, reset: bool = False) -> typing.Self:
        # Check the inputs
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=reset, **SKLEARN_INPUT_X_PARAMS)

        # scikit-learn's convention is that fit shouldn't mutate the input parameters; we have to
        # deep copy the provided estimator in order to respect this convention
        if not hasattr(self, "instance_"):
            self._copy_estimator()

        # Call learn_one for each observation
        self.labels_ = np.empty(len(X_valid), dtype=np.int32)
        for i, (x, _) in enumerate(STREAM_METHODS[type(X_valid)](X_valid)):
            self.instance_.learn_one(x)
            label = self.instance_.predict_one(x)
            self.labels_[i] = label

        return self

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> typing.Self:
        """Fits to an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Reset the state if already fitted
        self.__dict__.pop("instance_", None)

        # Fit with one pass of the dataset
        return self._partial_fit(X, y, reset=True)

    def partial_fit(self, X: ArrayLike, y: ArrayLike) -> typing.Self:
        """Fits incrementally on a portion of a dataset.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).
        y
            array-like of shape n_samples.

        Returns
        -------
        self

        """
        # Fit with one pass of the dataset
        return self._partial_fit(X, y, reset=not hasattr(self, "n_features_in_"))

    def predict(self, X: ArrayLike) -> NDArray[np.int32]:
        """Predicts the target of an entire dataset contained in memory.

        Parameters
        ----------
        X
            array-like of shape (n_samples, n_features).

        Returns
        -------
        Transformed output.

        """
        # Check the fit method has been called
        utils.validation.check_is_fitted(self, attributes="instance_")

        # Check the input
        X_valid: NDArray[typing.Any] = validate_data(self, X, reset=False, **SKLEARN_INPUT_X_PARAMS)

        # Call predict_proba_one for each observation
        y_pred = np.empty(len(X_valid), dtype=np.int32)
        for i, (x, _) in enumerate(STREAM_METHODS[type(X_valid)](X_valid)):
            y_pred[i] = self.instance_.predict_one(x)

        return y_pred

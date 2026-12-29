from __future__ import annotations

import datetime as dt
import inspect
import itertools
import time
import typing

from river import base, metrics, stream, utils
from river.base.clusterer import has_centers
from river.base.estimator import unwrap_estimator
from river.base.typing import (
    ClfTarget,
    ClusterCenters,
    ClusterPoint,
    FeatureName,
    Sample,
    SampleWithKwargs,
)
from river.compose._routing import method_params, route
from river.compose.pipeline import Pipeline
from river.metrics.base import ClusteringMetric, _MetricUpdate
from river.stream.qa import Delay, Moment
from river.utils.rolling import Rollable

__all__ = ["progressive_val_score"]

_FeatureKey = typing.TypeVar("_FeatureKey", bound=FeatureName)
_FeatureValue = typing.TypeVar("_FeatureValue")
_Kwarg = typing.TypeVar("_Kwarg")
_Target = typing.TypeVar("_Target")
_TargetContra = typing.TypeVar("_TargetContra", contravariant=True)
_EvaluationDataset: typing.TypeAlias = typing.Iterable[
    Sample[dict[_FeatureKey, _FeatureValue], _Target]
    | SampleWithKwargs[dict[_FeatureKey, _FeatureValue], _Target, _Kwarg]
]
_ClusterMetric = typing.TypeVar("_ClusterMetric", bound=ClusteringMetric)
_Predict: typing.TypeAlias = typing.Callable[..., object]
_QueryResult: typing.TypeAlias = tuple[ClfTarget | dict[ClfTarget, float] | None, bool]
_Query: typing.TypeAlias = typing.Callable[..., _QueryResult]
_UpdateMetric: typing.TypeAlias = typing.Callable[[object, _Target, object], None]
_ClusterUpdate: typing.TypeAlias = typing.Callable[[ClusterPoint, int, ClusterCenters], None]


class _ClusterPrediction(typing.NamedTuple):
    label: int
    features: ClusterPoint
    centers: ClusterCenters | None


class _ModelMetric(typing.Protocol):
    def works_with(self, model: base.Estimator) -> bool: ...


_Metric = typing.TypeVar("_Metric", bound=_ModelMetric)
_MetricCo = typing.TypeVar("_MetricCo", bound=_ModelMetric, covariant=True)


class _EvaluationMetric(_ModelMetric, typing.Protocol[_TargetContra, _MetricCo]):
    def _evaluation_update(self) -> tuple[_MetricCo, _MetricUpdate[_TargetContra]]: ...


class _RollingMetric(_ModelMetric, Rollable, typing.Protocol):
    pass


_WrappedMetric = typing.TypeVar("_WrappedMetric", bound=_RollingMetric)
_WrappedMetricCo = typing.TypeVar("_WrappedMetricCo", bound=_RollingMetric, covariant=True)


class _RollingTargetMetric(
    _EvaluationMetric[_TargetContra, _WrappedMetricCo],
    _RollingMetric,
    typing.Protocol[_TargetContra, _WrappedMetricCo],
):
    pass


if typing.TYPE_CHECKING:

    class _Checkpoint(dict[str, object]):
        @typing.overload
        def __getitem__(self, key: typing.Literal["Step", "Samples used", "Memory"], /) -> int: ...

        @typing.overload
        def __getitem__(self, key: typing.Literal["Time"], /) -> dt.timedelta: ...

        @typing.overload
        def __getitem__(self, key: str, /) -> object: ...

        def __getitem__(self, key: str, /) -> object:
            return super().__getitem__(key)

else:
    _Checkpoint = dict


class _PrintFile(typing.Protocol):
    def write(self, value: str, /) -> object: ...

    def flush(self) -> object: ...


class _PrintKwargs(typing.TypedDict, total=False):
    sep: str | None
    end: str | None
    file: _PrintFile | None
    flush: bool


def _progressive_validation(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: _ModelMetric | utils.Rolling[_RollingMetric],
    update: _MetricUpdate[_Target] | None,
    *,
    kind: base.Estimator,
    query: _Query | None,
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    step: int = 1,
    measure_time: bool = False,
    measure_memory: bool = False,
    yield_predictions: bool = False,
) -> typing.Iterator[_Checkpoint]:
    # Build predict/learn/update closures once — shared by both fast and general paths.
    # Using closures avoids per-sample isinstance checks and branching.

    # Predict closure: score_one + classify for anomaly filters, predict_proba_one or predict_one
    predict: _Predict
    if isinstance(kind, base.AnomalyFilter):
        _score: typing.Callable[..., float] = getattr(model, "score_one")
        _classify: typing.Callable[[float], bool] = getattr(model, "classify")

        def predict(x: object, **kwargs: object) -> bool:
            return _classify(_score(x, **kwargs))

    elif isinstance(kind, base.AnomalyDetector):
        predict = getattr(model, "score_one")
    else:
        use_probabilities = isinstance(kind, base.Classifier) and not getattr(
            metric, "requires_labels"
        )
        predict = getattr(model, "predict_proba_one" if use_probabilities else "predict_one")

    # Learn closure: supervised vs unsupervised dispatch
    _learn_one: typing.Callable[..., None] = getattr(model, "learn_one")
    learn: typing.Callable[..., None]
    if model._supervised:
        learn = _learn_one
    else:

        def learn(x: object, _y: object = None, **kwargs: object) -> None:
            _learn_one(x, **kwargs)

    # Metric update closure: uniform (x, y, y_pred) signature for all metric types.
    metric_update: _UpdateMetric[_Target]
    window = metric if isinstance(metric, utils.Rolling) else None
    reported_metric = window.obj if window is not None else metric
    if isinstance(reported_metric, ClusteringMetric):
        cluster_update: _ClusterUpdate = (
            window.update if window is not None else reported_metric.update
        )
        predict, metric_update = _build_clustering_closures(
            reported_metric,
            model,
            cluster_update,
            snapshot=window is not None or delay is not None,
        )
    else:
        assert update is not None
        _metric_update = update

        def metric_update(x: object, y: _Target, y_pred: object) -> None:
            _metric_update(y_true=y, y_pred=y_pred)

    # If we are dealing with an active learner, we need to check whether or not a label should be
    # used for training or not. We'll also record how many times labels were used.
    n_samples_learned = 0

    # Check once whether the model's learn_one accepts a sample weight parameter.
    _learn_params = inspect.signature(_learn_one).parameters
    _model_accepts_w = "w" in _learn_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in _learn_params.values()
    )

    checkpoints = itertools.count(step, step) if step else iter(())
    prev_checkpoint = None
    next_checkpoint = next(checkpoints, None)
    n_total_answers = 0
    if measure_time:
        start = time.perf_counter()

    def report(y_pred: object) -> _Checkpoint:
        state = _Checkpoint()
        if isinstance(reported_metric, metrics.base.Metrics):
            for m in reported_metric:
                state[m.__class__.__name__] = m
        else:
            state[reported_metric.__class__.__name__] = metric
        state["Step"] = n_total_answers
        if query is not None:
            state["Samples used"] = n_samples_learned
        if measure_time:
            now = time.perf_counter()
            state["Time"] = dt.timedelta(seconds=now - start)
        if measure_memory:
            state["Memory"] = model._raw_memory_usage
        if yield_predictions:
            state["Prediction"] = y_pred.label if isinstance(y_pred, _ClusterPrediction) else y_pred

        return state

    # Fast path: no delay — the common case.
    # Iterates the dataset directly, skipping simulate_qa and the preds dict.
    if delay is None and query is None:
        for sample in dataset:
            if len(sample) == 2:
                x, y = sample
                kwargs = w = None
                y_pred = predict(x)
            else:
                x, y, kwargs = sample
                w = kwargs.pop("w", None)
                y_pred = predict(x, **kwargs)

            if y_pred is not None and y_pred != {}:
                metric_update(x, y, y_pred)
            if kwargs is None:
                learn(x, y)
            elif w is not None and _model_accepts_w:
                learn(x, y, w=w, **kwargs)
            else:
                learn(x, y, **kwargs)

            n_total_answers += 1
            if n_total_answers == next_checkpoint:
                yield report(y_pred=y_pred)
                prev_checkpoint = next_checkpoint
                next_checkpoint = next(checkpoints, None)
        else:
            if prev_checkpoint and n_total_answers != prev_checkpoint:
                yield report(y_pred=None)
        return

    # General path: delayed labels or active learning — uses simulate_qa with preds dict.
    preds: dict[int, tuple[object, bool, object]] = {}
    for i, x, y, *extra in stream.simulate_qa(dataset, moment, delay, copy=True):
        kwargs = extra[0] if extra else {}
        w = kwargs.pop("w", None)

        # Case 1: no ground truth, just make a prediction
        if i not in preds:
            if query is None:
                y_pred, ask_for_label = predict(x, **kwargs), True
            else:
                y_pred, ask_for_label = query(x, **kwargs)
            preds[i] = y_pred, ask_for_label, w
            continue

        # Case 2: there's a ground truth, model and metric can be updated
        y_pred, use_label, sample_w = preds.pop(i)

        if y_pred is not None and y_pred != {}:
            metric_update(x, y, y_pred)

        if use_label:
            n_samples_learned += 1
            if sample_w is not None and _model_accepts_w:
                learn(x, y, w=sample_w, **kwargs)
            else:
                learn(x, y, **kwargs)

        # Yield current results
        n_total_answers += 1
        if n_total_answers == next_checkpoint:
            yield report(y_pred=y_pred)
            prev_checkpoint = next_checkpoint
            next_checkpoint = next(checkpoints, None)
    else:
        # If the dataset was exhausted, we need to make sure that we yield the final results
        if prev_checkpoint and n_total_answers != prev_checkpoint:
            yield report(y_pred=None)


def iter_progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: _EvaluationMetric[_Target, _ModelMetric]
    | ClusteringMetric
    | utils.Rolling[_RollingTargetMetric[_Target, _WrappedMetric] | ClusteringMetric],
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    step: int = 1,
    measure_time: bool = False,
    measure_memory: bool = False,
    yield_predictions: bool = False,
) -> typing.Iterator[_Checkpoint]:
    """Evaluate the performance of a model on a streaming dataset and yields results.

    This does exactly the same as `evaluate.progressive_val_score`. The only difference is that
    this function returns an iterator, yielding results at every step. This can be useful if you
    want to have control over what you do with the results. For instance, you might want to plot
    the results.

    Parameters
    ----------
    dataset
        The stream of observations against which the model will be evaluated. Each element is
        an `(x, y)` pair or an `(x, y, kwargs)` triple where `kwargs` is a `dict` of extra
        parameters passed to `learn_one`. To supply per-sample weights, include a `"w"` key
        in `kwargs`, e.g. `(x, y, {"w": 2.0})`. The weight is forwarded to `learn_one` for
        models that accept a `w` parameter (e.g. `linear_model.LogisticRegression`).
    model
        The model to evaluate.
    metric
        The metric used to evaluate the model's predictions.
    moment
        The attribute used for measuring time. If a callable is passed, then it is expected to take
        as input a `dict` of features. If `None`, then the observations are implicitly timestamped
        in the order in which they arrive.
    delay
        The amount to wait before revealing the target associated with each observation to the
        model. This value is expected to be able to sum with the `moment` value. For instance, if
        `moment` is a `datetime.date`, then `delay` is expected to be a `datetime.timedelta`. If a
        callable is passed, then it is expected to take as input a `dict` of features and the
        target. If a `str` is passed, then it will be used to access the relevant field from the
        features. If `None` is passed, then no delay will be used, which leads to doing standard
        online validation, and `moment` is ignored.
    step
        Iteration number at which to yield results. This only takes into account the
        predictions, and not the training steps.
    measure_time
        Whether or not to measure the elapsed time.
    measure_memory
        Whether or not to measure the memory usage of the model.
    yield_predictions
        Whether or not to include predictions. If step is 1, then this is equivalent to yielding
        the predictions at every iterations. Otherwise, not all predictions will be yielded.

    Examples
    --------
    Take the following model:

    >>> from river import linear_model
    >>> from river import preprocessing

    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     linear_model.LogisticRegression()
    ... )

    We can evaluate it on the `Phishing` dataset as so:

    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import metrics

    >>> steps = evaluate.iter_progressive_val_score(
    ...     model=model,
    ...     dataset=datasets.Phishing(),
    ...     metric=metrics.ROCAUC(),
    ...     step=200
    ... )

    >>> for step in steps:
    ...     print(step)
    {'ROCAUC': ROCAUC: 90.76%, 'Step': 200}
    {'ROCAUC': ROCAUC: 92.60%, 'Step': 400}
    {'ROCAUC': ROCAUC: 93.67%, 'Step': 600}
    {'ROCAUC': ROCAUC: 94.41%, 'Step': 800}
    {'ROCAUC': ROCAUC: 95.10%, 'Step': 1000}
    {'ROCAUC': ROCAUC: 95.31%, 'Step': 1200}
    {'ROCAUC': ROCAUC: 95.34%, 'Step': 1250}

    The `yield_predictions` parameter can be used to include the predictions in the results:

    >>> import itertools

    >>> steps = evaluate.iter_progressive_val_score(
    ...     model=model,
    ...     dataset=datasets.Phishing(),
    ...     metric=metrics.ROCAUC(),
    ...     step=1,
    ...     yield_predictions=True
    ... )

    >>> for step in itertools.islice(steps, 100, 105):
    ...    print(step)
    {'ROCAUC': ROCAUC: 95.80%, 'Step': 101, 'Prediction': {False: 0.966..., True: 0.033...}}
    {'ROCAUC': ROCAUC: 95.88%, 'Step': 102, 'Prediction': {False: 0.035..., True: 0.964...}}
    {'ROCAUC': ROCAUC: 95.97%, 'Step': 103, 'Prediction': {False: 0.043..., True: 0.956...}}
    {'ROCAUC': ROCAUC: 96.00%, 'Step': 104, 'Prediction': {False: 0.816..., True: 0.183...}}
    {'ROCAUC': ROCAUC: 96.08%, 'Step': 105, 'Prediction': {False: 0.041..., True: 0.958...}}

    References
    ----------
    [^1]: [Beating the Hold-Out: Bounds for K-fold and Progressive Cross-Validation](http://hunch.net/~jl/projects/prediction_bounds/progressive_validation/coltfinal.pdf)
    [^2]: [Grzenda, M., Gomes, H.M. and Bifet, A., 2019. Delayed labelling evaluation for data streams. Data Mining and Knowledge Discovery, pp.1-30](https://link.springer.com/content/pdf/10.1007%2Fs10618-019-00654-y.pdf)

    """
    concrete_metric, update = _prepare_metric(metric, model)
    kind = unwrap_estimator(model)
    query = _build_active_query(model, kind, concrete_metric)
    yield from _progressive_validation(
        dataset,
        model,
        concrete_metric,
        update,
        kind=kind,
        query=query,
        moment=moment,
        delay=delay,
        step=step,
        measure_time=measure_time,
        measure_memory=measure_memory,
        yield_predictions=yield_predictions,
    )


@typing.overload
def progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: _EvaluationMetric[_Target, _Metric],
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    print_every: int = 0,
    show_time: bool = False,
    show_memory: bool = False,
    **print_kwargs: typing.Unpack[_PrintKwargs],
) -> _Metric: ...


@typing.overload
def progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: _ClusterMetric,
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    print_every: int = 0,
    show_time: bool = False,
    show_memory: bool = False,
    **print_kwargs: typing.Unpack[_PrintKwargs],
) -> _ClusterMetric: ...


@typing.overload
def progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: utils.Rolling[_ClusterMetric],
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    print_every: int = 0,
    show_time: bool = False,
    show_memory: bool = False,
    **print_kwargs: typing.Unpack[_PrintKwargs],
) -> utils.Rolling[_ClusterMetric]: ...


@typing.overload
def progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: utils.Rolling[_RollingTargetMetric[_Target, _WrappedMetric]],
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    print_every: int = 0,
    show_time: bool = False,
    show_memory: bool = False,
    **print_kwargs: typing.Unpack[_PrintKwargs],
) -> utils.Rolling[_WrappedMetric]: ...


def progressive_val_score(
    dataset: _EvaluationDataset[_FeatureKey, _FeatureValue, _Target, _Kwarg],
    model: base.Estimator,
    metric: _EvaluationMetric[_Target, _ModelMetric]
    | ClusteringMetric
    | utils.Rolling[_RollingTargetMetric[_Target, _WrappedMetric] | ClusteringMetric],
    moment: Moment[_FeatureKey] = None,
    delay: Delay[_FeatureKey] = None,
    print_every: int = 0,
    show_time: bool = False,
    show_memory: bool = False,
    **print_kwargs: typing.Unpack[_PrintKwargs],
) -> _ModelMetric | utils.Rolling[_RollingMetric]:
    """Evaluate the performance of a model on a streaming dataset.

    This method is the canonical way to evaluate a model's performance. When used correctly, it
    allows you to exactly assess how a model would have performed in a production scenario.

    `dataset` is converted into a stream of questions and answers. At each step the model is either
    asked to predict an observation, or is either updated. The target is only revealed to the model
    after a certain amount of time, which is determined by the `delay` parameter. Note that under
    the hood this uses the `stream.simulate_qa` function to go through the data in arrival order.

    By default, there is no delay, which means that the samples are processed one after the other.
    When there is no delay, this function essentially performs progressive validation. When there
    is a delay, then we refer to it as delayed progressive validation.

    It is recommended to use this method when you want to determine a model's performance on a
    dataset. In particular, it is advised to use the `delay` parameter in order to get a reliable
    assessment. Indeed, in a production scenario, it is often the case that ground truths are made
    available after a certain amount of time. By using this method, you can reproduce this scenario
    and therefore truthfully assess what would have been the performance of a model on a given
    dataset.

    Parameters
    ----------
    dataset
        The stream of observations against which the model will be evaluated. Each element is
        an `(x, y)` pair or an `(x, y, kwargs)` triple where `kwargs` is a `dict` of extra
        parameters passed to `learn_one`. To supply per-sample weights, include a `"w"` key
        in `kwargs`, e.g. `(x, y, {"w": 2.0})`. The weight is forwarded to `learn_one` for
        models that accept a `w` parameter (e.g. `linear_model.LogisticRegression`).
    model
        The model to evaluate.
    metric
        The metric used to evaluate the model's predictions.
    moment
        The attribute used for measuring time. If a callable is passed, then it is expected to take
        as input a `dict` of features. If `None`, then the observations are implicitly timestamped
        in the order in which they arrive.
    delay
        The amount to wait before revealing the target associated with each observation to the
        model. This value is expected to be able to sum with the `moment` value. For instance, if
        `moment` is a `datetime.date`, then `delay` is expected to be a `datetime.timedelta`. If a
        callable is passed, then it is expected to take as input a `dict` of features and the
        target. If a `str` is passed, then it will be used to access the relevant field from the
        features. If `None` is passed, then no delay will be used, which leads to doing standard
        online validation, and `moment` is ignored.
    print_every
        Iteration number at which to print the current metric. This only takes into account the
        predictions, and not the training steps.
    show_time
        Whether or not to display the elapsed time.
    show_memory
        Whether or not to display the memory usage of the model.
    print_kwargs
        Extra keyword arguments are passed to the `print` function. For instance, this allows
        providing a `file` argument, which indicates where to output progress.

    Examples
    --------
    Take the following model:

    >>> from river import linear_model
    >>> from river import preprocessing

    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     linear_model.LogisticRegression()
    ... )

    We can evaluate it on the `Phishing` dataset as so:

    >>> from river import datasets
    >>> from river import evaluate
    >>> from river import metrics

    >>> evaluate.progressive_val_score(
    ...     model=model,
    ...     dataset=datasets.Phishing(),
    ...     metric=metrics.ROCAUC(),
    ...     print_every=200
    ... )
    [200] ROCAUC: 90.76%
    [400] ROCAUC: 92.60%
    [600] ROCAUC: 93.67%
    [800] ROCAUC: 94.41%
    [1,000] ROCAUC: 95.10%
    [1,200] ROCAUC: 95.31%
    [1,250] ROCAUC: 95.34%
    ROCAUC: 95.34%

    We haven't specified a delay, therefore this is strictly equivalent to the following piece
    of code:

    >>> model = (
    ...     preprocessing.StandardScaler() |
    ...     linear_model.LogisticRegression()
    ... )

    >>> metric = metrics.ROCAUC()

    >>> for x, y in datasets.Phishing():
    ...     y_pred = model.predict_proba_one(x)
    ...     metric.update(y, y_pred)
    ...     model.learn_one(x, y)

    >>> metric
    ROCAUC: 95.34%

    When `print_every` is specified, the current state is printed at regular intervals. Under
    the hood, Python's `print` method is being used. You can pass extra keyword arguments to
    modify its behavior. For instance, you may use the `file` argument if you want to log the
    progress to a file of your choice.

    >>> with open('progress.log', 'w') as f:
    ...     metric = evaluate.progressive_val_score(
    ...         model=model,
    ...         dataset=datasets.Phishing(),
    ...         metric=metrics.ROCAUC(),
    ...         print_every=200,
    ...         file=f
    ...     )

    >>> with open('progress.log') as f:
    ...     for line in f.read().splitlines():
    ...         print(line)
    [200] ROCAUC: 94.96%
    [400] ROCAUC: 95.33%
    [600] ROCAUC: 95.77%
    [800] ROCAUC: 96.03%
    [1,000] ROCAUC: 96.36%
    [1,200] ROCAUC: 96.48%
    [1,250] ROCAUC: 96.51%

    Note that the performance is slightly better than above because we haven't used a fresh
    copy of the model. Instead, we've reused the existing model which has already done a full
    pass on the data.

    >>> import os; os.remove('progress.log')

    References
    ----------
    [^1]: [Beating the Hold-Out: Bounds for K-fold and Progressive Cross-Validation](http://hunch.net/~jl/projects/prediction_bounds/progressive_validation/coltfinal.pdf)
    [^2]: [Grzenda, M., Gomes, H.M. and Bifet, A., 2019. Delayed labelling evaluation for data streams. Data Mining and Knowledge Discovery, pp.1-30](https://link.springer.com/content/pdf/10.1007%2Fs10618-019-00654-y.pdf)

    """
    concrete_metric, update = _prepare_metric(metric, model)
    kind = unwrap_estimator(model)
    query = _build_active_query(model, kind, concrete_metric)
    checkpoints = _progressive_validation(
        dataset=dataset,
        model=model,
        metric=concrete_metric,
        update=update,
        kind=kind,
        query=query,
        moment=moment,
        delay=delay,
        step=print_every,
        measure_time=show_time,
        measure_memory=show_memory,
    )

    for checkpoint in checkpoints:
        msg = f"[{checkpoint['Step']:,d}] {concrete_metric}"
        if query is not None:
            msg += f" – {checkpoint['Samples used']:,d} samples used"
        if show_time:
            elapsed = checkpoint["Time"]
            H, rem = divmod(elapsed.seconds, 3600)
            M, S = divmod(rem, 60)
            msg += f" – {H:02d}:{M:02d}:{S:02d}"
        if show_memory:
            memory = checkpoint["Memory"]
            msg += f" – {utils.pretty.humanize_bytes(memory)}"
        print(msg, **print_kwargs)

    return concrete_metric


def _prepare_metric(
    metric: _EvaluationMetric[_Target, _ModelMetric]
    | ClusteringMetric
    | utils.Rolling[_RollingTargetMetric[_Target, _WrappedMetric] | ClusteringMetric],
    model: base.Estimator,
) -> tuple[_ModelMetric | utils.Rolling[_RollingMetric], _MetricUpdate[_Target] | None]:
    inner_metric = metric.obj if isinstance(metric, utils.Rolling) else metric
    if not inner_metric.works_with(model):
        raise ValueError(f"{inner_metric.__class__.__name__} metric is not compatible with {model}")
    if isinstance(inner_metric, ClusteringMetric):
        return metric, None
    if isinstance(metric, utils.Rolling):
        return metric, metric.update
    if hasattr(metric, "_evaluation_update"):
        return metric._evaluation_update()
    return metric, getattr(metric, "update")


def _transform_pipeline(
    model: Pipeline, x: dict[FeatureName, typing.Any], params: dict[str, object]
) -> dict[FeatureName, typing.Any]:
    step: base.Estimator = model
    while isinstance(step, Pipeline):
        x, step = step._transform_one(x, params)
    return x


def _build_active_query(
    model: base.Estimator,
    terminal: base.Estimator,
    metric: _ModelMetric | utils.Rolling[_RollingMetric],
) -> _Query | None:
    from river.active.base import ActiveLearningClassifier

    if not isinstance(terminal, ActiveLearningClassifier):
        return None

    use_probabilities = not getattr(metric, "requires_labels")
    query = terminal.query_proba_one if use_probabilities else terminal.query_one
    if isinstance(model, ActiveLearningClassifier):
        return query
    if not isinstance(model, Pipeline):
        return None

    accepted = method_params(terminal, "query_proba_one" if use_probabilities else "query_one")

    def query_pipeline(x: dict[FeatureName, typing.Any], **kwargs: object) -> _QueryResult:
        return query(_transform_pipeline(model, x, kwargs), **route(accepted, kwargs))

    return query_pipeline


def _build_clustering_closures(
    metric: ClusteringMetric,
    model: base.Estimator,
    update_cluster: _ClusterUpdate,
    *,
    snapshot: bool,
) -> tuple[_Predict, _UpdateMetric[object]]:
    """Build predict and metric-update closures for clustering evaluation.

    Clustering metrics expect ``(x, y_pred, centers)`` rather than
    ``(y_true, y_pred)``.  When the model is a pipeline the raw features
    must be transformed through every step except the final clusterer so
    that ``x`` and ``centers`` live in the same feature space.

    Returns ``(predict, metric_update)`` where both closures share a single
    transform pass for pipelines, avoiding redundant work.
    """
    clusterer = unwrap_estimator(model)
    if not has_centers(clusterer):
        raise ValueError(f"{metric.__class__.__name__} metric is not compatible with {model}")

    pipeline = model if isinstance(model, Pipeline) else None
    predict_cluster: typing.Callable[..., int | None] = (
        clusterer.predict_one if pipeline is not None else getattr(model, "predict_one")
    )

    def predict(x: dict[FeatureName, typing.Any], **kwargs: object) -> _ClusterPrediction | None:
        if pipeline is not None:
            x = _transform_pipeline(pipeline, x, kwargs)
        label = predict_cluster(x, **kwargs)
        if label is None:
            return None

        centers = clusterer.centers
        if snapshot and centers is not None:
            x = x.copy()
            centers = {key: center.copy() for key, center in centers.items()}
        return _ClusterPrediction(label, x, centers)

    def update(x: object, y: object, prediction: _ClusterPrediction) -> None:
        if prediction.centers is not None:
            update_cluster(prediction.features, prediction.label, prediction.centers)

    return predict, typing.cast("_UpdateMetric[object]", update)

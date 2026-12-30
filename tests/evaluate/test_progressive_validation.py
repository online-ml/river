"""Regression tests for progressive_val_score optimizations."""

from __future__ import annotations

import datetime as dt
import typing

import pytest

from river import (
    active,
    base,
    cluster,
    compose,
    datasets,
    dummy,
    ensemble,
    evaluate,
    linear_model,
    metrics,
    multiclass,
    preprocessing,
    stream,
    utils,
)
from river.base.typing import Sample, SampleWithKwargs


def test_progressive_val_score_basic():
    """Basic progressive validation produces expected metric."""
    model = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    metric = evaluate.progressive_val_score(
        dataset=datasets.Phishing(),
        model=model,
        metric=metrics.Accuracy(),
    )
    # Sanity: accuracy should be well above random (50%)
    assert metric.get() > 0.80


def test_progressive_val_score_no_delay_matches_manual():
    """No-delay progressive validation matches manual predict-then-learn loop."""
    dataset = datasets.Phishing()

    # Method 1: progressive_val_score
    model1 = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    metric1 = evaluate.progressive_val_score(
        dataset=dataset,
        model=model1,
        metric=metrics.ROCAUC(),
    )

    # Method 2: manual loop (the ground truth)
    model2 = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    metric2 = metrics.ROCAUC()
    for x, y in dataset:
        y_pred = model2.predict_proba_one(x)
        metric2.update(y, y_pred)
        model2.learn_one(x, y)

    assert abs(metric1.get() - metric2.get()) < 1e-10


def test_progressive_val_score_rolling_metric_evicts():
    rows = [({}, label) for label in [False, False, False, False, True, True]]
    metric = utils.Rolling(metrics.Accuracy, window_size=2)
    result = evaluate.progressive_val_score(rows, dummy.PriorClassifier(), metric)
    assert result is metric
    assert metric.get() == 0.0
    assert len(metric.window) == 2


def test_iter_progressive_val_score_rolling_roc_auc():
    rows = [({}, label) for label in [False, False, False, True, True]]
    metric = utils.Rolling(metrics.ROCAUC, window_size=2)
    checkpoints = evaluate.iter_progressive_val_score(rows, dummy.PriorClassifier(), metric)
    results = []
    for checkpoint in checkpoints:
        assert checkpoint["ROCAUC"] is metric
        results.append(metric.get())
    assert results == [0.0, 0.0, 0.0, 0.5, 0.0]


def test_progressive_val_score_with_delay():
    """Delayed progressive validation still works correctly with a constant delay."""
    from river import stream

    # Use simulate_qa directly to verify delayed behavior
    time_table = [
        ({"date": dt.datetime(2020, 1, 1, 20, 0, 0), "val": 1.0}, 10),
        ({"date": dt.datetime(2020, 1, 1, 20, 10, 0), "val": 2.0}, 20),
        ({"date": dt.datetime(2020, 1, 1, 20, 20, 0), "val": 3.0}, 30),
    ]

    events = list(
        stream.simulate_qa(
            time_table,
            moment="date",
            delay=dt.timedelta(minutes=5),
        )
    )
    # With 5-min delay: questions come at t=0,10,20; answers at t=5,15,25
    # So order should be: Q0, A0, Q1, A1, Q2, A2
    assert len(events) == 6
    # First event is a question (y=None)
    assert events[0][2] is None
    # Second event is the answer for sample 0
    assert events[1][0] == 0
    assert events[1][2] == 10


def test_progressive_val_score_regressor():
    """Regression task works correctly."""
    model = preprocessing.StandardScaler() | linear_model.LinearRegression()
    metric = evaluate.progressive_val_score(
        dataset=datasets.TrumpApproval(),
        model=model,
        metric=metrics.MAE(),
    )
    # MAE should be reasonable (not infinite or zero)
    assert 0.0 < metric.get() < 10.0


def test_progressive_val_score_anomaly_filter():
    """AnomalyFilter models are scored correctly via the fast path."""
    from river import anomaly

    model = anomaly.QuantileFilter(anomaly.OneClassSVM(nu=0.2), q=0.995)
    metric = evaluate.progressive_val_score(
        dataset=datasets.CreditCard().take(2500),
        model=model,
        metric=metrics.ROCAUC(),
    )
    # Should produce a meaningful ROCAUC, not near-zero
    assert metric.get() > 0.50


def test_iter_progressive_val_score():
    """iter_progressive_val_score yields correct checkpoints."""
    model = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    steps = list(
        evaluate.iter_progressive_val_score(
            dataset=datasets.Phishing(),
            model=model,
            metric=metrics.Accuracy(),
            step=500,
        )
    )
    # Should have checkpoints at 500, 1000, and final (1250)
    assert len(steps) >= 2
    assert steps[0]["Step"] == 500
    assert steps[1]["Step"] == 1000


def test_public_evaluation_annotations_resolve() -> None:
    for function in (
        evaluate.evaluate,
        evaluate.iter_evaluate,
        evaluate.progressive_val_score,
        evaluate.iter_progressive_val_score,
    ):
        assert typing.get_type_hints(function)


def test_progressive_validation_checkpoint_fields() -> None:
    metric = metrics.Accuracy()
    report = next(
        evaluate.iter_progressive_val_score(
            datasets.Phishing().take(5),
            linear_model.LogisticRegression(),
            metric,
            step=5,
            measure_time=True,
            measure_memory=True,
        )
    )

    assert type(report) is dict
    assert typing.assert_type(report["Step"], int) == 5
    assert typing.assert_type(report["Memory"], int) > 0
    assert typing.assert_type(report["Time"], dt.timedelta).total_seconds() >= 0
    assert report["Accuracy"] is metric


def test_progressive_validation_custom_metric_without_base_class():
    class Count:
        updates = 0

        def works_with(self, model):
            return True

        def update(self, y_true, y_pred):
            self.updates += 1

    metric = Count()
    result = evaluate.progressive_val_score(
        [({"x": 1.0}, 2.0), ({"x": 2.0}, 4.0)], linear_model.LinearRegression(), metric
    )

    assert result is metric
    assert result.updates == 2


def test_progressive_val_score_with_sample_weights():
    """Sample weights in dataset are forwarded to learn_one."""
    # Weighted dataset: upweight class 1, downweight class 0
    base_dataset = list(datasets.Phishing())
    weighted_dataset = [(x, y, {"w": 5.0 if y else 0.1}) for x, y in base_dataset]

    model_weighted = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    metric_weighted = evaluate.progressive_val_score(
        dataset=weighted_dataset,
        model=model_weighted,
        metric=metrics.Accuracy(),
    )

    model_uniform = preprocessing.StandardScaler() | linear_model.LogisticRegression()
    metric_uniform = evaluate.progressive_val_score(
        dataset=base_dataset,
        model=model_uniform,
        metric=metrics.Accuracy(),
    )

    # Heavily skewed weights should produce a different accuracy than uniform
    assert metric_weighted.get() != metric_uniform.get()


def test_progressive_val_score_weights_no_w_param():
    """Models without a w parameter ignore dataset weights gracefully."""
    from river import tree

    dataset = [(x, y, {"w": 2.0}) for x, y in list(datasets.Phishing())[:100]]

    # HoeffdingTreeClassifier.learn_one does not accept w
    model = tree.HoeffdingTreeClassifier()
    metric = evaluate.progressive_val_score(
        dataset=dataset,
        model=model,
        metric=metrics.Accuracy(),
    )
    # Should run without error and produce a valid metric
    assert 0.0 <= metric.get() <= 1.0


def test_progressive_val_score_delayed_mixed_samples() -> None:
    dataset: list[
        Sample[dict[str, float], int] | SampleWithKwargs[dict[str, float], int, float]
    ] = [
        ({"x": 1.0}, 2),
        ({"x": 2.0}, 4, {"w": 3.0}),
        ({"x": 3.0}, 6),
    ]
    model = linear_model.LinearRegression()
    metric = metrics.MAE()
    result = evaluate.progressive_val_score(
        dataset, model, metric, moment=lambda x: int(x["x"]), delay=1
    )

    expected = linear_model.LinearRegression()
    expected.learn_one({"x": 1.0}, 2)
    expected.learn_one({"x": 2.0}, 4, w=3.0)
    expected.learn_one({"x": 3.0}, 6)

    typing.assert_type(result, metrics.MAE)
    assert result is metric
    assert model.weights == expected.weights
    assert model.intercept == expected.intercept


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

_CLUSTER_DATA = [
    [1, 2],
    [1, 4],
    [1, 0],
    [4, 2],
    [4, 4],
    [4, 0],
    [-2, 2],
    [-2, 4],
    [-2, 0],
]


def test_progressive_val_score_clustering():
    """Clustering metrics work with progressive_val_score."""
    model = cluster.KMeans(n_clusters=3, halflife=0.4, sigma=3, seed=0)
    metric = evaluate.progressive_val_score(
        dataset=stream.iter_array(_CLUSTER_DATA),
        model=model,
        metric=metrics.Silhouette(),
    )
    assert 0.0 < metric.get() < 1.0


def test_progressive_val_score_clustering_matches_manual():
    """Clustering progressive_val_score matches a manual predict-then-learn loop."""
    model1 = cluster.KMeans(n_clusters=3, halflife=0.4, sigma=3, seed=0)
    metric1 = evaluate.progressive_val_score(
        dataset=stream.iter_array(_CLUSTER_DATA),
        model=model1,
        metric=metrics.Silhouette(),
    )

    model2 = cluster.KMeans(n_clusters=3, halflife=0.4, sigma=3, seed=0)
    metric2 = metrics.Silhouette()
    for x, _ in stream.iter_array(_CLUSTER_DATA):
        y_pred = model2.predict_one(x)
        metric2.update(x, y_pred, model2.centers)
        model2.learn_one(x)

    assert abs(metric1.get() - metric2.get()) < 1e-10


def test_progressive_val_score_clustering_pipeline():
    """Clustering metrics work when the model is a pipeline."""
    model = compose.Pipeline(
        preprocessing.StandardScaler(),
        cluster.KMeans(n_clusters=3, halflife=0.4, sigma=3, seed=0),
    )
    metric = evaluate.progressive_val_score(
        dataset=stream.iter_array(_CLUSTER_DATA),
        model=model,
        metric=metrics.Silhouette(),
    )
    assert 0.0 < metric.get() < 1.0


class _MovingCentroids(base.Clusterer):
    def __init__(self):
        self.centers = {0: {"x": 0.0}, 1: {"x": 10.0}}

    def learn_one(self, x):
        for center in self.centers.values():
            center["x"] += 1

    def predict_one(self, x):
        return 0


def test_rolling_clustering_evicts_using_original_centroids():
    wrapper = utils.Rolling(metrics.Silhouette, window_size=2)
    result = evaluate.progressive_val_score(
        [({"x": x}, None) for x in (1.0, 3.0, 5.0)], _MovingCentroids(), wrapper
    )

    assert result is wrapper
    assert len(wrapper.window) == 2
    assert wrapper.obj.get() == pytest.approx((2 + 3) / (8 + 7))


def test_delayed_clustering_keeps_each_prediction_with_its_inputs():
    def double(x):
        return {"x": 2 * x["x"]}

    model = compose.FuncTransformer(double) | _MovingCentroids()
    reports = evaluate.iter_progressive_val_score(
        [({"x": x}, None) for x in (0.5, 1.5, 2.5)],
        model,
        metrics.Silhouette(),
        delay=2,
        yield_predictions=True,
    )
    scores = [(report["Prediction"], report["Silhouette"].get()) for report in reports]

    assert [label for label, _ in scores] == [0, 0, 0]
    assert [score for _, score in scores] == pytest.approx([1 / 9, 4 / 16, 8 / 22])


@pytest.mark.parametrize("metric_class", [metrics.Accuracy, metrics.CrossEntropy])
@pytest.mark.parametrize("delay", [None, 1])
def test_pipeline_with_active_classifier_queries_in_transformed_space(metric_class, delay, capsys):
    metric = metric_class()

    class SelectiveClassifier(active.base.ActiveLearningClassifier):
        def _ask_for_label(self, x, y_pred):
            assert set(x) == {"selected"}
            return x["selected"] % 2 == 0

    model = compose.Pipeline(
        compose.Select("selected", "other"),
        compose.Pipeline(
            compose.Select("selected"), SelectiveClassifier(linear_model.LogisticRegression())
        ),
    )
    rows = [({"selected": i, "other": 1, "ignored": 2}, True) for i in range(4)]

    checkpoints = list(
        evaluate.iter_progressive_val_score(
            rows, model, metric, delay=delay, step=1, yield_predictions=True
        )
    )

    assert [checkpoint["Samples used"] for checkpoint in checkpoints] == [1, 1, 2, 2]
    predictions = [checkpoint["Prediction"] for checkpoint in checkpoints]
    if metric.requires_labels:
        assert all(isinstance(prediction, bool) for prediction in predictions)
    else:
        assert all(isinstance(prediction, dict) for prediction in predictions)

    evaluate.progressive_val_score(
        rows, model.clone(), metric_class(), delay=delay, print_every=len(rows)
    )
    assert capsys.readouterr().out.rstrip().endswith("2 samples used")


def test_silhouette_rejects_clusterer_without_centroids():
    model = cluster.TextClust()

    assert not metrics.Silhouette().works_with(model)
    with pytest.raises(ValueError, match="Silhouette metric is not compatible"):
        evaluate.progressive_val_score([({"term": 1.0}, None)], model, metrics.Silhouette())


def test_silhouette_compatibility_does_not_compute_centroids():
    model = cluster.DBSTREAM()

    assert metrics.Silhouette().works_with(model)
    assert not model.clustering_is_up_to_date


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize(
    "classifier",
    [
        multiclass.OneVsOneClassifier(linear_model.LogisticRegression()),
        multiclass.OutputCodeClassifier(linear_model.LogisticRegression(), code_size=8, seed=42),
        ensemble.VotingClassifier(
            [linear_model.LogisticRegression(), dummy.PriorClassifier()], use_probabilities=False
        ),
    ],
)
def test_delayed_metrics_use_the_requested_prediction_method(
    pipeline: bool, classifier: base.Classifier
) -> None:
    model = classifier.clone()
    candidate = preprocessing.StandardScaler() | model if pipeline else model

    rows = [({"t": i}, bool(i % 2)) for i in range(10)]
    for probability_metric in (metrics.LogLoss(), utils.Rolling(metrics.LogLoss, window_size=3)):
        with pytest.raises(NotImplementedError, match="predict_proba_one"):
            list(
                evaluate.iter_progressive_val_score(
                    rows, candidate.clone(), probability_metric, moment="t", delay=2
                )
            )

    accuracy = evaluate.progressive_val_score(
        rows, candidate, metrics.Accuracy(), moment="t", delay=2
    )
    assert accuracy.cm.total_weight > 0


def test_delayed_log_loss_accepts_soft_voting_in_a_pipeline() -> None:
    model = preprocessing.StandardScaler() | ensemble.VotingClassifier(
        [linear_model.LogisticRegression(), dummy.PriorClassifier()]
    )
    metric = metrics.LogLoss()
    assert metric.works_with(model)

    rows = [({"t": i, "x": i % 2}, bool(i % 2)) for i in range(10)]
    result = evaluate.progressive_val_score(rows, model, metric, moment="t", delay=2)
    assert result is metric
    assert 0 < result.get() < 5

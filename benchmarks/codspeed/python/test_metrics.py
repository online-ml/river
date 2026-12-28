import pytest
from marks import benchmark
from workloads import label_pairs, multiclass_stream, score_pairs

from river import metrics, utils


@benchmark("metrics")
def test_accuracy_update(benchmark) -> None:
    pairs = label_pairs()

    def run() -> None:
        metric = metrics.Accuracy()
        for y_true, y_pred in pairs:
            metric.update(y_true, y_pred)

    benchmark(run)


@benchmark("metrics")
def test_f1_update(benchmark) -> None:
    pairs = label_pairs()

    def run() -> None:
        metric = metrics.F1()
        for y_true, y_pred in pairs:
            metric.update(y_true, y_pred)

    benchmark(run)


@benchmark("metrics")
def test_rocauc_update(benchmark) -> None:
    pairs = score_pairs()

    def run() -> None:
        metric = metrics.ROCAUC()
        for y_true, score in pairs:
            metric.update(y_true, score)

    benchmark(run)


@benchmark("metrics")
@pytest.mark.parametrize("get_every", [1, 100])
def test_rolling_rocauc(benchmark, get_every: int) -> None:
    pairs = score_pairs()

    def run() -> None:
        metric = utils.Rolling(metrics.ROCAUC, window_size=250)
        for i, (y_true, score) in enumerate(pairs, start=1):
            metric.update(y_true, score)
            if i % get_every == 0:
                metric.get()

    benchmark(run)


@benchmark("metrics")
def test_classification_report_update(benchmark) -> None:
    labels = [y for _, y in multiclass_stream()]
    pairs = list(zip(labels, labels[1:] + labels[:1]))

    def run() -> None:
        metric = metrics.ClassificationReport()
        for y_true, y_pred in pairs:
            metric.update(y_true, y_pred)

    benchmark(run)

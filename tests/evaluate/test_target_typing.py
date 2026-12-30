from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest


def test_progressive_validation_target_types(tmp_path: Path) -> None:
    mypy = pytest.importorskip("mypy.api")
    config = Path(__file__).resolve().parents[2] / "pyproject.toml"
    valid = dedent(
        """\
        from typing import assert_type

        from river import base, evaluate, linear_model, metrics, preprocessing, stats, utils
        from river.base.typing import FeatureName
        from river.metrics.base import BaseMetric

        def score(metric: BaseMetric[float]) -> float:
            return metric.get()

        assert_type(score(metrics.MAE()), float)
        assert_type(score(metrics.Silhouette()), float)

        class CustomMetric(metrics.base.Metric[str]):
            pass

        class LegacyMetric(metrics.base.Metric):
            pass

        numbers: list[tuple[dict[str, float], float]] = [({"x": 1.0}, 2.5)]
        labels: list[tuple[dict[str, float], str]] = [({"x": 1.0}, "yes")]
        weighted: list[tuple[dict[str, float], int, dict[str, float]]] = [
            ({"x": 1.0}, 2, {"w": 3.0})
        ]
        regressor = preprocessing.StandardScaler() | linear_model.LinearRegression()
        classifier = linear_model.SoftmaxRegression()
        assert_type(evaluate.progressive_val_score(weighted, regressor, metrics.MAE()), metrics.MAE)
        assert_type(evaluate.progressive_val_score(labels, classifier, metrics.Accuracy()), metrics.Accuracy)
        assert_type(
            evaluate.progressive_val_score(numbers, regressor, metrics.MAE() + metrics.R2()),
            metrics.base.Metrics[float],
        )
        collection = evaluate.progressive_val_score(numbers, regressor, metrics.MAE() + metrics.R2())
        assert_type(collection.get(), list[float])
        evaluate.iter_progressive_val_score(labels, classifier, metrics.Accuracy() + metrics.MicroF1())
        rolling = utils.Rolling(metrics.MAE, window_size=2)
        assert_type(rolling.obj, metrics.MAE)
        assert_type(evaluate.progressive_val_score(numbers, regressor, rolling), utils.Rolling[metrics.MAE])

        def extensions(model: base.Estimator, custom: CustomMetric, legacy: LegacyMetric,
                       clustering: metrics.Silhouette) -> None:
            assert_type(evaluate.progressive_val_score(labels, model, custom), CustomMetric)
            assert_type(evaluate.progressive_val_score(numbers, model, legacy), LegacyMetric)
            assert_type(evaluate.progressive_val_score([({}, None)], model, clustering), metrics.Silhouette)
            rolling_cluster = utils.Rolling(metrics.Silhouette, window_size=2)
            assert_type(evaluate.progressive_val_score([({}, None)], model, rolling_cluster), utils.Rolling[metrics.Silhouette])
            per_output = metrics.multioutput.PerOutput(metrics.MAE())
            multi_targets = [({"x": 1.0}, {"y": 2.0})]
            assert_type(evaluate.progressive_val_score(multi_targets, model, per_output), metrics.multioutput.PerOutput)
            assert_type(per_output.get(), dict[FeatureName, metrics.base.Metric])
            assert_type(per_output.metric.get(), float)

        def either(model: base.Estimator, metric: metrics.MAE | metrics.Silhouette) -> None:
            assert_type(evaluate.progressive_val_score(numbers, model, metric), metrics.MAE | metrics.Silhouette)
        """
    )
    invalid = (
        "evaluate.progressive_val_score(labels, regressor, metrics.MAE())",
        "evaluate.iter_progressive_val_score(labels, regressor, metrics.MAE() + metrics.R2())",
        "evaluate.progressive_val_score(numbers, classifier, metrics.Accuracy())",
        "evaluate.iter_progressive_val_score(numbers, classifier, metrics.Accuracy())",
        "evaluate.progressive_val_score(numbers, regressor, utils.Rolling(stats.Mean, window_size=2))",
        "evaluate.progressive_val_score(labels, regressor, rolling)",
        "evaluate.iter_progressive_val_score(labels, regressor, rolling)",
    )
    probe = tmp_path / "evaluation_consumer.py"
    probe.write_text(valid + "\n".join(invalid) + "\n")

    output, stderr, status = mypy.run(
        [
            "--config-file",
            str(config),
            "--python-version=3.11",
            "--implicit-optional",
            "--follow-imports=silent",
            "--no-error-summary",
            "--cache-dir",
            str(tmp_path / "cache"),
            str(probe),
        ]
    )

    first_invalid = len(valid.splitlines()) + 1
    error_lines = [
        int(line.partition(": error:")[0].rsplit(":", 1)[-1])
        for line in output.splitlines()
        if ": error:" in line
    ]
    assert status == 1 and error_lines == list(
        range(first_invalid, first_invalid + len(invalid))
    ), output + stderr

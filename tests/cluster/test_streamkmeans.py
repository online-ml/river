from __future__ import annotations

from river import cluster
from river.base.typing import ClusterPoint


def test_streamkmeans_predicts_before_learning() -> None:
    assert cluster.STREAMKMeans(seed=42).predict_one({"x": 0.0}) == 0


def test_streamkmeans_copies_buffered_points() -> None:
    model = cluster.STREAMKMeans(chunk_size=2, seed=42)
    reference = cluster.STREAMKMeans(chunk_size=2, seed=42)
    x: ClusterPoint = {"x": 1.0}
    model.learn_one(x)
    reference.learn_one(x.copy())
    x["x"] = 10.0

    for estimator in (model, reference):
        estimator.learn_one({"x": 2.0})

    assert model.centers == reference.centers

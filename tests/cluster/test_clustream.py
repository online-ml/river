from __future__ import annotations

from river import cluster
from river.cluster.clustream import CluStreamMicroCluster


def test_clustream_learns_emerging_features() -> None:
    model = cluster.CluStream(max_micro_clusters=1, n_macro_clusters=1, time_gap=1, seed=42)
    model.learn_one({"first": 1.0})
    model.learn_one({"second": 2.0})

    assert model.micro_clusters[0].center == {"first": 1.0, "second": 2.0}


def test_merging_micro_clusters_preserves_both_feature_sets() -> None:
    first = CluStreamMicroCluster({"first": 1.0}, w=1.0, timestamp=0)
    second = CluStreamMicroCluster({"second": 2.0}, w=1.0, timestamp=1)
    first += second
    second.insert({"second": 4.0}, w=1.0, timestamp=2)

    assert first.center == {"first": 1.0, "second": 2.0}

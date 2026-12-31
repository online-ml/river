from __future__ import annotations

from river import cluster


def test_odac_accepts_missing_single_series() -> None:
    model = cluster.ODAC(n_min=2)
    model.learn_one({"series": 1.0})
    model.learn_one({"other": 2.0})

    assert model.n_active_clusters == 1
    assert model._root_node.d1 == 0.0

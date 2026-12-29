from __future__ import annotations

import pytest

from river import forest


@pytest.mark.parametrize(("max_features", "expected"), [(2, 2), (-2, 3)])
def test_oxt_honors_integer_feature_count(max_features: int, expected: int) -> None:
    model = forest.OXTRegressor(n_models=3, max_features=max_features, seed=42)
    model.learn_one({i: float(i) for i in range(5)}, 0.0)

    assert [member.max_features for member in model] == [expected] * 3


def test_oxt_can_sample_features_with_a_single_feature() -> None:
    model = forest.OXTRegressor(n_models=3, max_features="random", seed=42)
    model.learn_one({"only_feature": 1.0}, 0.0)

    assert [member.max_features for member in model] == [1, 1, 1]

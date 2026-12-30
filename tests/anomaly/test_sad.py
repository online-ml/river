from __future__ import annotations

import math

from river import anomaly, stats


def test_score_with_uninitialized_quantile() -> None:
    model = anomaly.StandardAbsoluteDeviation(sub_stat=stats.Quantile(0.5))

    assert model.score_one(None, 3.0) == 0.0

    model.learn_one(None, 1.0)
    model.learn_one(None, 2.0)
    model.learn_one(None, 3.0)
    assert math.isclose(model.score_one(None, 3.0), 1.0)

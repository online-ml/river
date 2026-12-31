from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from typing import Any, SupportsFloat


def assert_predictions_are_close(y1: object, y2: object) -> None:
    if isinstance(y1, Mapping):
        assert isinstance(y2, Mapping)
        assert y1.keys() == y2.keys()
        for k in y1:
            assert_predictions_are_close(y1[k], y2[k])
    elif isinstance(y1, float):
        # Two NaNs are considered equivalent here: estimators that have not yet
        # observed any data may legitimately return NaN, and two clones in the
        # same state should agree on that.
        if math.isnan(y1) and isinstance(y2, float) and math.isnan(y2):
            return
        assert isinstance(y2, SupportsFloat)
        assert math.isclose(y1, y2, rel_tol=1e-06)
    else:
        assert y1 == y2


def seed_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    """Look for "seed" keys and sets the value."""

    def seed_param(value: object) -> object:
        if isinstance(value, dict):
            return seed_params(value, seed)
        if (
            isinstance(value, tuple)
            and len(value) == 2
            and inspect.isclass(value[0])
            and isinstance(value[1], dict)
        ):
            return value[0], seed_params(value[1], seed)
        return value

    return {name: seed if name == "seed" else seed_param(param) for name, param in params.items()}

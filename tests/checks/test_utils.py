from __future__ import annotations

from river import linear_model
from river.checks.utils import seed_params


def test_seed_params_handles_plain_and_nested_tuples() -> None:
    params = {
        "empty": (),
        "single": (linear_model.LinearRegression,),
        "model": (linear_model.LinearRegression, {"seed": None}),
    }

    assert seed_params(params, seed=42) == {
        "empty": (),
        "single": (linear_model.LinearRegression,),
        "model": (linear_model.LinearRegression, {"seed": 42}),
    }

"""Time series forecasting."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

from . import base
from .holt_winters import HoltWinters
from .metrics import ForecastingMetric, HorizonAggMetric, HorizonMetric
from .snarimax import SNARIMAX
from .theta import Theta


# River 0.24.0 deprecated both forecasting evaluation aliases in this module.
def iter_evaluate(
    *args: Any, **kwargs: Any
) -> Iterator[tuple[dict[Any, Any] | None, float, list[float], HorizonMetric]]:
    """Deprecated: use `evaluate.iter_evaluate` instead."""  # noqa: D401
    warnings.warn(
        "`time_series.iter_evaluate` is deprecated and will be removed in a future release; "
        "use `evaluate.iter_evaluate` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from river import evaluate

    return evaluate.iter_evaluate(*args, **kwargs)


def evaluate(*args: Any, **kwargs: Any) -> HorizonMetric:
    """Deprecated: use `evaluate.evaluate` instead."""  # noqa: D401
    warnings.warn(
        "`time_series.evaluate` is deprecated and will be removed in a future release; "
        "use `evaluate.evaluate` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from river import evaluate as _evaluate

    return _evaluate.evaluate(*args, **kwargs)


__all__ = [
    "base",
    "evaluate",
    "iter_evaluate",
    "ForecastingMetric",
    "HorizonAggMetric",
    "HorizonMetric",
    "HoltWinters",
    "SNARIMAX",
    "Theta",
]

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

from river import stream
from river.base.typing import FeatureName, Sample

from . import base


class AirlinePassengers(base.FileDataset[Sample[dict[FeatureName, dt.datetime], int]]):
    """Monthly number of international airline passengers.

    The stream contains 144 items and only one single feature, which is the month. The goal is to
    predict the number of passengers each month by capturing the trend and the seasonality of the
    data.

    References
    ----------
    [^1]: [International airline passengers: monthly totals in thousands. Jan 49 – Dec 60](https://rdrr.io/r/datasets/AirPassengers.html)

    """

    def __init__(self) -> None:
        super().__init__(
            filename="airline-passengers.csv",
            task=base.REG,
            n_features=1,
            n_samples=144,
        )

    def __iter__(self) -> Iterator[Sample[dict[FeatureName, dt.datetime], int]]:
        return stream.iter_csv(
            self.path,
            target="passengers",
            converters={"passengers": int},
            parse_dates={"month": "%Y-%m"},
        )

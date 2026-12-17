import datetime as dt
import random

import pytest
from marks import benchmark
from workloads import high_dim_stream

from river import stats, utils


@benchmark("utils")
def test_vectordict_arithmetic(benchmark) -> None:
    dict_a = high_dim_stream(2)[0][0]
    dict_b = high_dim_stream(2)[1][0]
    u = utils.VectorDict(dict_a)
    v = utils.VectorDict(dict_b)

    def run() -> None:
        for _ in range(1_000):
            (u + v) * 2 - u
            u @ v

    benchmark(run)


@benchmark("utils")
@pytest.mark.parametrize("out_of_order", [False, True], ids=["ordered", "out_of_order"])
def test_time_rolling_update(benchmark, out_of_order: bool) -> None:
    rng = random.Random(42)
    start = dt.datetime(2026, 1, 1)
    window_size = 4096
    period = dt.timedelta(seconds=window_size)
    warmup = [(float(i % 97), start + dt.timedelta(seconds=i)) for i in range(window_size)]
    events = []
    for i in range(window_size, 3 * window_size):
        delay = rng.randint(1, window_size) if out_of_order and i % 2 else 0
        events.append((float(i % 97), start + dt.timedelta(seconds=i - delay)))

    def run() -> None:
        rolling = utils.TimeRolling(stats.Mean, period)
        update = rolling.update
        for x, t in warmup:
            update(x, t=t)
        for x, t in events:
            update(x, t=t)

    benchmark(run)

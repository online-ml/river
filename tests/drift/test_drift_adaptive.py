import numpy as np
from benchmarks.drift_scenario_demo import references, stream
from river.drift.event_benchmark import collect_alarms
from benchmarks.drift_adaptive_demo import LevelSpread, interval_scores, spread_stream

def test_interval_scores():
    r = interval_scores(references([3000], 100), [2900, 2960, 3100, 3500])
    assert r == (1, 0, 2, 1, 10.0)

def test_spread_stream():
    x, y = stream(0, 1, [3000]), spread_stream(0, 1, [3000])
    assert np.array_equal(x[:3000], y[:3000]) and 1.8 < y[3000:].std() < 2.2

def test_level_spread():
    d = LevelSpread()
    alarms = collect_alarms(d, spread_stream(0, 1, [3000]))
    assert 3000 <= alarms[0] <= 3120 and d.sources[0] == "spread"


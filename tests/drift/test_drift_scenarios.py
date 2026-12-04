import numpy as np
from benchmarks.drift_scenario_demo import mixture, references, stream
from river.drift.event_benchmark import collect_alarms, score_events

def test_seeded_streams():
    assert np.array_equal(stream(0, 100, [3000]), stream(0, 100, [3000]))

def test_transitions():
    p = mixture(100, [3000])
    assert p[2949] == 0 and 0 < p[2950] < p[3048] < 1 and p[3049] == 1
    p = mixture(1, [2000,4000])
    assert list(p[[1999, 2000, 3999, 4000]]) == [0, 1, 1, 0]
    assert 0.2 < stream(0, 500, [3000])[2750:3000].mean() < 0.8

def test_references():
    r = references([3000], 100)
    assert list(r.values()) == [[2950], [3000], [3049]]
    assert score_events(r["onset"], [2970], 30)["matched"] == 1
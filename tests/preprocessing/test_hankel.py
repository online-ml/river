from __future__ import annotations

import contextlib
import pickle

import pytest

from river import compose, linear_model, preprocessing


def test_window_ends_with_input_and_orders_oldest_first():
    h = preprocessing.Hankelizer(w=3)
    for t in range(5):
        h.learn_one({"a": t})

    assert h.transform_one({"a": 99}) == {"a_0": 3, "a_1": 4, "a_2": 99}


def test_input_just_learned_is_not_counted_twice():
    h = preprocessing.Hankelizer(w=3)
    for t in range(4):
        h.learn_one({"a": t})
    x = {"a": 4}
    h.learn_one(x)

    assert h.transform_one(x) == {"a_0": 2, "a_1": 3, "a_2": 4}


def test_equal_but_distinct_dict_is_treated_as_new():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})
    h.learn_one({"a": 2})

    assert h.transform_one({"a": 2}) == {"a_0": 2, "a_1": 2}


def test_repeated_values_keep_their_lags():
    h = preprocessing.Hankelizer(w=3)
    stream = [{"a": 1}, {"a": 5}, {"a": 5}, {"a": 5}]
    out = []
    for x in stream:
        h.learn_one(x)
        out.append(h.transform_one(x))

    assert out[-1] == {"a_0": 5, "a_1": 5, "a_2": 5}
    assert out[2] == {"a_0": 1, "a_1": 5, "a_2": 5}


def test_window_slides_at_boundary():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})
    h.learn_one({"a": 2})
    assert h.transform_one({"a": 0}) == {"a_0": 2, "a_1": 0}

    h.learn_one({"a": 3})
    assert h.transform_one({"a": 0}) == {"a_0": 3, "a_1": 0}
    assert len(h._window) == 2


@pytest.mark.parametrize("w", [0, -1])
def test_w_below_one_raises(w):
    with pytest.raises(ValueError, match="w must be at least 1"):
        preprocessing.Hankelizer(w=w)


def test_learn_transform_one_matches_learn_then_transform():
    a = preprocessing.Hankelizer(w=3)
    b = preprocessing.Hankelizer(w=3)
    for t in range(5):
        x = {"a": t, "b": t * t}
        b.learn_one(x)
        assert a.learn_transform_one(x) == b.transform_one(x)


class _Recorder(preprocessing.Hankelizer):
    def __init__(self, w=2, return_partial="copy"):
        super().__init__(w, return_partial)
        self.log = []

    def transform_one(self, x):
        out = super().transform_one(x)
        self.log.append(out)
        return out


@pytest.mark.parametrize("during_predict", [False, True])
def test_pipeline_predicts_on_same_window_it_learns_on(during_predict):
    h = _Recorder(w=2)
    model = h | linear_model.LinearRegression()
    ctx = compose.learn_during_predict() if during_predict else contextlib.nullcontext()
    with ctx:
        for t in range(1, 5):
            x = {"a": float(t)}
            model.predict_one(x)
            model.learn_one(x, 0.0)

    predicted, learned = h.log[0::2], h.log[1::2]
    assert predicted == learned
    assert learned[-1] == {"a_0": 3.0, "a_1": 4.0}


def test_pickle_round_trip_keeps_window_and_drops_last_learned():
    h = preprocessing.Hankelizer(w=2)
    x = {"a": 1}
    h.learn_one(x)

    restored = pickle.loads(pickle.dumps(h))

    assert restored._last_learned is None
    assert restored.transform_one({"a": 2}) == {"a_0": 1, "a_1": 2}

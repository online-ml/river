from __future__ import annotations

import contextlib
import math
import pickle

import pytest

from river import checks, compose, linear_model, preprocessing


@pytest.mark.parametrize(
    "params",
    [
        {"w": 1},
        {"w": 5},
        {"w": 3, "return_partial": True},
        {"w": 1, "return_partial": False},
    ],
)
def test_check_estimator(params):
    checks.check_estimator(preprocessing.Hankelizer(**params))


def test_lag_index_is_distance_from_input_and_newest_comes_first():
    h = preprocessing.Hankelizer(w=3)
    for t in range(5):
        h.learn_one({"a": t})

    out = h.transform_one({"a": 99})

    assert out == {"a_0": 99, "a_1": 4, "a_2": 3}
    assert list(out) == ["a_0", "a_1", "a_2"]


def test_lag_names_do_not_depend_on_w():
    short = preprocessing.Hankelizer(w=2)
    long = preprocessing.Hankelizer(w=3)
    for t in range(4):
        x = {"a": t}
        short.learn_one(x)
        long.learn_one(x)

    out_short = short.transform_one({"a": 9})
    out_long = long.transform_one({"a": 9})

    assert out_short.items() <= out_long.items()


def test_input_just_learned_is_not_counted_twice():
    h = preprocessing.Hankelizer(w=3)
    for t in range(4):
        h.learn_one({"a": t})
    x = {"a": 4}
    h.learn_one(x)

    assert h.transform_one(x) == {"a_0": 4, "a_1": 3, "a_2": 2}


def test_equal_but_distinct_dict_is_treated_as_new():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})
    h.learn_one({"a": 2})

    assert h.transform_one({"a": 2}) == {"a_0": 2, "a_1": 2}


def test_learned_input_mutated_in_place_is_treated_as_new():
    h = preprocessing.Hankelizer(w=2)
    x = {"a": 1}
    h.learn_one(x)
    x["a"] = 2

    assert h.transform_one(x) == {"a_0": 2, "a_1": 1}


@pytest.mark.parametrize("return_partial", ["Copy", "nan", 1, 0, None, 1.0])
def test_invalid_return_partial_raises(return_partial):
    with pytest.raises(ValueError, match="return_partial"):
        preprocessing.Hankelizer(return_partial=return_partial)


def test_repeated_values_keep_their_lags():
    h = preprocessing.Hankelizer(w=3)
    stream = [{"a": 1}, {"a": 5}, {"a": 5}, {"a": 5}]
    out = []
    for x in stream:
        h.learn_one(x)
        out.append(h.transform_one(x))

    assert out[-1] == {"a_0": 5, "a_1": 5, "a_2": 5}
    assert out[2] == {"a_0": 5, "a_1": 5, "a_2": 1}


def test_output_has_w_times_n_features_keys():
    h = preprocessing.Hankelizer(w=4)
    for t in range(3):
        h.learn_one({"a": t, "b": -t, "c": 2 * t})

    assert len(h.transform_one({"a": 9, "b": 9, "c": 9})) == 4 * 3


def test_window_slides_at_boundary():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})
    h.learn_one({"a": 2})
    assert h.transform_one({"a": 0}) == {"a_0": 0, "a_1": 2}

    h.learn_one({"a": 3})
    assert h.transform_one({"a": 0}) == {"a_0": 0, "a_1": 3}
    assert len(h._window) == 2


@pytest.mark.parametrize("w", [0, -1])
def test_w_below_one_raises(w):
    with pytest.raises(ValueError, match="w must be at least 1"):
        preprocessing.Hankelizer(w=w)


def test_w_one_is_identity():
    h = preprocessing.Hankelizer(w=1, return_partial=False)
    h.learn_one({"a": 1, "b": 2})

    assert h.transform_one({"a": 0, "b": 0}) == {"a_0": 0, "b_0": 0}


def test_copy_pads_with_oldest_snapshot():
    h = preprocessing.Hankelizer(w=4)
    h.learn_one({"a": 1})

    assert h.transform_one({"a": 2}) == {"a_0": 2, "a_1": 1, "a_2": 1, "a_3": 1}


def test_partial_window_keeps_all_learned_history():
    h = preprocessing.Hankelizer(w=4)
    h.learn_one({"a": 0})
    h.learn_one({"a": 1})

    assert h.transform_one({"a": 9}) == {"a_0": 9, "a_1": 1, "a_2": 0, "a_3": 0}


def test_nan_pads_missing_lags():
    h = preprocessing.Hankelizer(w=3, return_partial=True)
    h.learn_one({"a": 1, "b": 2})

    out = h.transform_one({"a": 3, "b": 4})

    assert math.isnan(out["a_2"])
    assert math.isnan(out["b_2"])
    assert {k: v for k, v in out.items() if not k.endswith("_2")} == {
        "a_0": 3,
        "b_0": 4,
        "a_1": 1,
        "b_1": 2,
    }


def test_no_partial_raises_until_window_is_full():
    h = preprocessing.Hankelizer(w=3, return_partial=False)
    for t in range(2):
        x = {"a": t}
        h.learn_one(x)
        with pytest.raises(ValueError, match="window is not full"):
            h.transform_one(x)

    x = {"a": 2}
    h.learn_one(x)
    assert h.transform_one(x) == {"a_0": 2, "a_1": 1, "a_2": 0}


def test_transform_before_learn_copies_input():
    h = preprocessing.Hankelizer(w=2)

    assert h.transform_one({"a": 7}) == {"a_0": 7, "a_1": 7}
    assert len(h._window) == 0


def test_transform_before_learn_nan_pads_input():
    h = preprocessing.Hankelizer(w=2, return_partial=True)

    out = h.transform_one({"a": 7})

    assert math.isnan(out["a_1"])
    assert out["a_0"] == 7
    assert len(h._window) == 0


def test_transform_before_learn_raises_without_partial():
    h = preprocessing.Hankelizer(w=2, return_partial=False)

    with pytest.raises(ValueError):
        h.transform_one({"a": 7})


def test_empty_input():
    h = preprocessing.Hankelizer(w=3)
    assert h.transform_one({}) == {}

    h.learn_one({})
    assert h.transform_one({}) == {}


def test_new_feature_key_appears_only_in_its_lags():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})

    assert h.transform_one({"a": 2, "b": 3}) == {"a_0": 2, "b_0": 3, "a_1": 1}


def test_missing_feature_key_is_dropped_from_its_lag():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1, "b": 2})

    assert h.transform_one({"a": 3}) == {"a_0": 3, "a_1": 1, "b_1": 2}


def test_nan_padding_uses_keys_of_oldest_snapshot():
    h = preprocessing.Hankelizer(w=3, return_partial=True)
    h.learn_one({"a": 1})

    out = h.transform_one({"a": 2, "b": 3})

    assert set(out) == {"a_0", "b_0", "a_1", "a_2"}
    assert math.isnan(out["a_2"])


@pytest.mark.parametrize("value", [math.inf, -math.inf, 0.0, -0.0, 1e308, -1e-308])
def test_numeric_edge_values_pass_through(value):
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": value})

    assert h.transform_one({"a": value}) == {"a_0": value, "a_1": value}


def test_nan_values_pass_through():
    h = preprocessing.Hankelizer(w=2, return_partial=False)
    h.learn_one({"a": math.nan})

    out = h.transform_one({"a": 1.0})

    assert math.isnan(out["a_1"])
    assert out["a_0"] == 1.0


def test_learn_one_copies_input():
    h = preprocessing.Hankelizer(w=2)
    x = {"a": 1}
    h.learn_one(x)

    x["a"] = 100
    x["b"] = 5

    assert h.transform_one({"a": 2}) == {"a_0": 2, "a_1": 1}


def test_transform_one_does_not_mutate_input_or_state():
    h = preprocessing.Hankelizer(w=2)
    h.learn_one({"a": 1})
    x = {"a": 2}
    before = pickle.dumps(h)

    h.transform_one(x)

    assert x == {"a": 2}
    assert pickle.dumps(h) == before


def test_learn_transform_one_matches_learn_then_transform():
    a = preprocessing.Hankelizer(w=3)
    b = preprocessing.Hankelizer(w=3)
    for t in range(5):
        x = {"a": t, "b": t * t}
        b.learn_one(x)
        assert a.learn_transform_one(x) == b.transform_one(x)


def test_clone_resets_window():
    h = preprocessing.Hankelizer(w=3)
    h.learn_one({"a": 1})

    clone = h.clone()

    assert len(clone._window) == 0
    assert clone._window.maxlen == 3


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
    assert learned[-1] == {"a_0": 4.0, "a_1": 3.0}


def test_pickle_round_trip_keeps_window_and_drops_last_learned():
    h = preprocessing.Hankelizer(w=2)
    x = {"a": 1}
    h.learn_one(x)

    restored = pickle.loads(pickle.dumps(h))

    assert restored._last_learned is None
    assert restored.transform_one({"a": 2}) == {"a_0": 2, "a_1": 1}

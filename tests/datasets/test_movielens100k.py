from __future__ import annotations

from pathlib import Path
from typing import assert_type

import pytest

from river import datasets
from river.base.typing import FeatureName


def test_movielens_samples_follow_unpack_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RIVER_DATA", str(tmp_path))
    paired = datasets.MovieLens100K()
    unpacked = datasets.MovieLens100K(unpack_user_and_item=True)
    paired.path.parent.mkdir()
    size = paired.path.write_text(
        "user\titem\trating\ttimestamp\trelease_date\tage\n10\t20\t3.5\t1000\t2000\t32\n"
    )
    paired.size = unpacked.size = size
    context = {"timestamp": 1000, "release_date": 2000, "age": 32.0}

    x, rating = next(iter(paired))
    assert x == {"user": "10", "item": "20", **context}
    assert rating == 3.5

    assert assert_type(next(paired.take(1)), tuple[dict[FeatureName, object], float]) == (
        {"user": "10", "item": "20", **context},
        3.5,
    )
    assert assert_type(
        next(unpacked.take(1)), tuple[dict[FeatureName, object], float, dict[str, str]]
    ) == (context, 3.5, {"user": "10", "item": "20"})

from collections import deque

import pytest
from marks import benchmark

from river.datasets import synth


@benchmark("datasets")
@pytest.mark.parametrize(
    ("n_numeric", "n_categorical", "first_leaf_level"),
    [(5, 5, 3), (1, 9, 5)],
    ids=["default", "categorical-heavy"],
)
def test_random_tree_iteration(
    benchmark, n_numeric: int, n_categorical: int, first_leaf_level: int
) -> None:
    def run() -> None:
        dataset = synth.RandomTree(
            seed_tree=42,
            seed_sample=42,
            n_num_features=n_numeric,
            n_cat_features=n_categorical,
            first_leaf_level=first_leaf_level,
        )
        deque(dataset.take(20_000), maxlen=0)

    benchmark(run)

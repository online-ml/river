from __future__ import annotations

import pytest

from river.datasets import synth


@pytest.mark.parametrize(
    ("n_numeric", "n_categorical", "labels"),
    [
        (2, 0, [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]),
        (0, 2, [1, 0, 0, 1, 1, 0, 1, 0, 1, 1]),
    ],
)
def test_random_tree_seeded_labels(n_numeric: int, n_categorical: int, labels: list[int]) -> None:
    dataset = synth.RandomTree(
        seed_tree=3,
        seed_sample=42,
        max_tree_depth=2,
        n_num_features=n_numeric,
        n_cat_features=n_categorical,
    )

    assert [y for _, y in dataset.take(len(labels))] == labels

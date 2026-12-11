from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from river import datasets
from river.base.typing import FeatureName, Sample


class Logical(datasets.base.SyntheticDataset[Sample[dict[FeatureName, int], dict[str, int]]]):
    """Logical functions stream generator.

    Make a toy dataset with three labels that represent the logical
    functions: `OR`, `XOR`, `AND` (functions of the 2D input).

    Data is generated in 'tiles' which contain the complete set of
    logical operations results. The tiles are repeated `n_tiles` times.
    Optionally, the generated data can be shuffled.

    Parameters
    ----------
    n_tiles
        Number of tiles to generate.
    shuffle
        If set, generated data will be shuffled.
    seed
        Random seed for reproducibility.

    Examples
    --------
    >>> from river.datasets import synth

    >>> dataset = synth.Logical(n_tiles=2, shuffle=True, seed=42)

    >>> for x, y in dataset.take(5):
    ...     print(x, y)
    {'A': 1, 'B': 1} {'OR': 1, 'XOR': 0, 'AND': 1}
    {'A': 0, 'B': 0} {'OR': 0, 'XOR': 0, 'AND': 0}
    {'A': 1, 'B': 0} {'OR': 1, 'XOR': 1, 'AND': 0}
    {'A': 1, 'B': 1} {'OR': 1, 'XOR': 0, 'AND': 1}
    {'A': 1, 'B': 0} {'OR': 1, 'XOR': 1, 'AND': 0}

    """

    def __init__(
        self,
        n_tiles: int = 1,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            n_features=2,
            n_outputs=3,
            n_samples=4 * n_tiles,
            task=datasets.base.MO_BINARY_CLF,
        )
        self.n_tiles = n_tiles
        self.shuffle = shuffle
        self.seed = seed
        self._rng: np.random.Generator
        self.feature_names = ["A", "B"]
        self.target_names = ["OR", "XOR", "AND"]

    def __iter__(self) -> Iterator[Sample[dict[FeatureName, int], dict[str, int]]]:
        self._rng = np.random.default_rng(self.seed)

        X, Y = self._make_logical(n_tiles=self.n_tiles, shuffle=self.shuffle)

        for xi, yi in zip(X, Y):
            yield (
                dict(zip(self.feature_names, xi.tolist())),
                dict(zip(self.target_names, yi.tolist())),
            )

    def _make_logical(
        self, n_tiles: int = 1, shuffle: bool = True
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """Make a toy dataset."""
        base_pattern = np.array(
            [
                # A  B  OR  XOR  AND
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [1, 0, 1, 1, 0],
                [1, 1, 1, 0, 1],
            ],
            dtype=int,
        )

        N, E = base_pattern.shape
        D = 2
        L = E - D

        pattern = np.zeros((N, E))
        pattern[:, 0:L] = base_pattern[:, D:E]
        pattern[:, L:E] = base_pattern[:, 0:D]
        pattern = np.tile(pattern, (n_tiles, 1))
        if shuffle:
            self._rng.shuffle(pattern)
        # return X, Y
        return (
            np.array(pattern[:, L:E], dtype=int),
            np.array(pattern[:, 0:L], dtype=int),
        )

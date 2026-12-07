from __future__ import annotations

import abc
from collections.abc import Iterator, Sequence
from typing import Any

from river import bandit, datasets
from river.base.typing import FeatureName

BanditObservation = tuple[dict[FeatureName, Any], bandit.base.ArmID, float]


class BanditDataset(datasets.base.Dataset):
    """Base class for bandit datasets.

    Parameters
    ----------
    n_features
        Number of features in the dataset.
    n_samples
        Number of samples in the dataset.
    n_classes
        Number of classes in the dataset, only applies to classification datasets.
    n_outputs
        Number of outputs the target is made of, only applies to multi-output datasets.
    sparse
        Whether the dataset is sparse or not.

    """

    def __init__(
        self,
        n_features: int,
        n_samples: int | None = None,
        n_classes: int | None = None,
        n_outputs: int | None = None,
        sparse: bool = False,
    ) -> None:
        super().__init__(
            task="BANDIT",
            n_features=n_features,
            n_samples=n_samples,
            n_classes=n_classes,
            n_outputs=n_outputs,
            sparse=sparse,
        )

    @property
    @abc.abstractmethod
    def arms(self) -> Sequence[bandit.base.ArmID]:
        """The list of arms that can be pulled."""

    @abc.abstractmethod
    def __iter__(self) -> Iterator[BanditObservation]: ...

    @property
    def _repr_content(self) -> dict[str, Any]:
        return {**super()._repr_content, "Arms": f"{len(self.arms):,d}"}

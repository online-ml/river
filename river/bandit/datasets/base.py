from __future__ import annotations

import abc

from river import datasets
from river.bandit.base import ArmID, Context

BanditSample = tuple[Context, ArmID, float]


class BanditDataset(datasets.base.Dataset[BanditSample]):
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
    def arms(self) -> list[ArmID]:
        """The list of arms that can be pulled."""

    @property
    def _repr_content(self) -> dict[str, str]:
        return {**super()._repr_content, "Arms": f"{len(self.arms):,d}"}

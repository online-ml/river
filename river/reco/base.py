from __future__ import annotations

import abc
import random
import typing

from river import base

if typing.TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from river import utils

    Weight = typing.TypeVar("Weight")
    Weights = dict[typing.Hashable, Weight] | utils.VectorDict[typing.Hashable, Weight]
    LatentVector = float | np.floating[typing.Any] | NDArray[np.floating[typing.Any]]

Context = dict[base.typing.FeatureName, typing.Any]
Reward = float


__all__ = ["Ranker"]


class Ranker(base.Estimator):
    """Base class for ranking models.

    Parameters
    ----------
    seed
        Random number generation seed. Set this for reproducibility.

    """

    def __init__(self, seed: int | None = None):
        self.seed = seed
        self._rng = random.Random(seed)

    @property
    def is_contextual(self) -> bool:
        return False

    @abc.abstractmethod
    def learn_one(
        self, user: typing.Hashable, item: typing.Hashable, y: Reward, x: Context | None = None
    ) -> None:
        """Fits a `user`-`item` pair and a real-valued target `y`.

        Parameters
        ----------
        user
            A user ID.
        item
            An item ID.
        y
            Reward feedback from the user for the item. This may be a boolean or a number.
        x
            Optional context to use.

        """

    @abc.abstractmethod
    def predict_one(
        self, user: typing.Hashable, item: typing.Hashable, x: Context | None = None
    ) -> Reward:
        """Predicts the target value of a set of features `x`.

        Parameters
        ----------
        user
            A user ID.
        item
            An item ID.
        x
            Optional context to use.

        Returns
        -------
        The predicted preference from the user for the item.

        """

    def rank(
        self, user: typing.Hashable, items: set[typing.Hashable], x: Context | None = None
    ) -> list[typing.Hashable]:
        """Rank models by decreasing order of preference for a given user.

        Parameters
        ----------
        user
            A user ID.
        items
            A set of items to rank.
        x
            Optional context to use.

        """
        preferences = {item: self.predict_one(user, item, x) for item in items}
        return sorted(preferences, key=preferences.__getitem__, reverse=True)

    def _unit_test_skips(self) -> set[str]:
        return {"check_emerging_features", "check_disappearing_features"}

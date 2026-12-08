"""Time Delay Embedding using Hankelization."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Literal

from river import base

__all__ = ["Hankelizer"]


class Hankelizer(base.Transformer):
    """Time Delay Embedding using Hankelization.

    Convert a time series into a time delay embedded Hankel vectors.

    Time delay embedding stacks the last `w` observations into one vector, so
    a memoryless model downstream sees recent history. It is the standard
    input to Hankel DMD and singular spectrum analysis [^1].

    Parameters
    ----------
    w
        The number of data snapshots to preserve.
    return_partial
        Whether to return partial Hankel matrices when the window is not full.
        Default ``"copy"`` fills missing entries with copies of the oldest
        snapshot; ``True`` fills missing entries with NaN; ``False`` raises
        until the window is full.

    Examples
    --------
    >>> from river import preprocessing

    >>> h = preprocessing.Hankelizer(w=3)
    >>> x = {"a": 1, "b": 2}
    >>> h.learn_one(x)
    >>> h.transform_one(x)
    {'a_0': 1, 'b_0': 2, 'a_1': 1, 'b_1': 2, 'a_2': 1, 'b_2': 2}

    >>> h = preprocessing.Hankelizer(w=3, return_partial=False)
    >>> h.learn_one(x)
    >>> h.transform_one(x)
    Traceback (most recent call last):
        ...
    ValueError: The window is not full yet. Set `return_partial` to True ...

    >>> h = preprocessing.Hankelizer(w=3, return_partial=True)
    >>> h.learn_one(x)
    >>> h.transform_one(x)
    {'a_0': 1, 'b_0': 2, 'a_1': nan, 'b_1': nan, 'a_2': nan, 'b_2': nan}

    The input of ``transform_one`` is always lag 0, and lag ``i`` is the sample
    learned ``i`` steps before it. A sample that has not been learned yet is
    therefore lag 0, and the learned history starts at lag 1.

    >>> h.learn_one({"a": 3, "b": 4})
    >>> h.transform_one({"a": 5, "b": 6})
    {'a_0': 5, 'b_0': 6, 'a_1': 3, 'b_1': 4, 'a_2': 1, 'b_2': 2}

    Transform and learn in one go.

    >>> h.learn_transform_one({"a": 5, "b": 6})
    {'a_0': 5, 'b_0': 6, 'a_1': 3, 'b_1': 4, 'a_2': 1, 'b_2': 2}

    Lagged features help a linear model on a slowly moving series.

    >>> from river import datasets, evaluate, linear_model, metrics

    >>> model = (
    ...     preprocessing.Hankelizer(w=3)
    ...     | preprocessing.StandardScaler()
    ...     | linear_model.LinearRegression()
    ... )
    >>> evaluate.progressive_val_score(datasets.TrumpApproval(), model, metrics.MAE())
    MAE: 1.23296

    References
    ----------
    [^1]: Takens, F. (1981). Detecting strange attractors in turbulence. In Dynamical Systems and Turbulence, Warwick 1980, Lecture Notes in Mathematics, vol. 898, pp. 366-381. Springer.

    """

    def __init__(self, w: int = 2, return_partial: bool | Literal["copy"] = "copy"):
        if w < 1:
            raise ValueError(f"w must be at least 1, got {w}")
        if not (return_partial is True or return_partial is False or return_partial == "copy"):
            raise ValueError(
                f"return_partial must be True, False or 'copy', got {return_partial!r}"
            )
        self.w = w
        self.return_partial = return_partial

        self._window: deque[dict] = deque(maxlen=self.w)
        self._last_learned: dict | None = None

    def __getstate__(self) -> Any:
        state = super().__getstate__()
        state.pop("_last_learned", None)
        return state

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        self._last_learned = None

    @classmethod
    def _unit_test_params(cls):
        yield {"w": 1}
        yield {"w": 5}
        yield {"w": 3, "return_partial": True}
        yield {"w": 1, "return_partial": False}

    def learn_one(self, x: dict) -> None:
        """Learn one sample from the data."""
        self._window.append(x.copy())
        self._last_learned = x

    def transform_one(self, x: dict) -> dict:
        """Transform one sample from the data.

        Parameters
        ----------
        x
            The input to transform.

        Returns
        -------
        dict
            The transformed sample.

        """
        past = list(self._window)
        if past and x is self._last_learned and x == past[-1]:
            past.pop()
        window = past[max(0, len(past) - self.w + 1) :] + [x]
        if not self.return_partial and len(window) < self.w:
            raise ValueError(
                "The window is not full yet. Set `return_partial` to True to return partial Hankel matrices."
            )
        n_missing = self.w - len(window)
        pad = window[0] if self.return_partial == "copy" else dict.fromkeys(window[0], math.nan)
        window = [pad] * n_missing + window
        return {f"{k}_{i}": v for i, d in enumerate(reversed(window)) for k, v in d.items()}

    def learn_transform_one(self, x: dict) -> dict:
        """Learn and transform one sample from the data."""
        self.learn_one(x)
        return self.transform_one(x)

"""Time Delay Embedding using Hankelization."""

from __future__ import annotations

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
    {'a_0': nan, 'b_0': nan, 'a_1': nan, 'b_1': nan, 'a_2': 1, 'b_2': 2}

    The input of ``transform_one`` is always the newest lag, and the older lags
    come from the samples passed to ``learn_one``. A sample that has not been
    learned yet is therefore placed after the learned history.

    >>> h.learn_one({"a": 3, "b": 4})
    >>> h.transform_one({"a": 5, "b": 6})
    {'a_0': 1, 'b_0': 2, 'a_1': 3, 'b_1': 4, 'a_2': 5, 'b_2': 6}
    >>> h._window
    deque([{'a': 1, 'b': 2}, {'a': 3, 'b': 4}], maxlen=3)

    Transform and learn in one go.

    >>> h.learn_transform_one({"a": 5, "b": 6})
    {'a_0': 1, 'b_0': 2, 'a_1': 3, 'b_1': 4, 'a_2': 5, 'b_2': 6}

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
        _window = past[len(past) - self.w + 1 :] + [x]
        w_past_current = len(_window)
        if not self.return_partial and w_past_current < self.w:
            raise ValueError(
                "The window is not full yet. Set `return_partial` to True to return partial Hankel matrices."
            )
        n_missing = self.w - w_past_current
        _window = [_window[0]] * n_missing + _window
        if self.return_partial != "copy":
            for i in range(n_missing):
                _window[i] = {k: float("nan") for k in _window[0]}
        return {f"{k}_{i}": v for i, d in enumerate(_window) for k, v in d.items()}

    def learn_transform_one(self, x: dict) -> dict:
        """Learn and transform one sample from the data."""
        self.learn_one(x)
        y = self.transform_one(x)
        return y

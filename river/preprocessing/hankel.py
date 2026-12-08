"""Time Delay Embedding using Hankelization."""

from __future__ import annotations

from collections import deque
from typing import Any, Literal

from river import base

__all__ = ["Hankelizer"]


class Hankelizer(base.Transformer):
    """Time Delay Embedding using Hankelization.

    Convert a time series into a time delay embedded Hankel vectors.

    Parameters
    ----------
    w
        The number of data snapshots to preserve
    return_partial
        Whether to return partial Hankel matrices when the
        window is not full. Default "copy" fills missing with copies.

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

    Todo:
        - [ ] Find out how to hankelize u while staying aligned with pipeline
    """

    def __init__(self, w: int = 2, return_partial: bool | Literal["copy"] = "copy"):
        """Initialize the Hankelizer model."""
        if w < 1:
            raise ValueError(f"w must be at least 1, got {w}")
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

        TODO: consider raising an runtime error, when transform one is called before any learning has been done.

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
        if past and x is self._last_learned:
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

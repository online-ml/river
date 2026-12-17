from __future__ import annotations

import abc
import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, cast

from river import base

__all__ = ["Bivariate", "Link", "RollingUnivariate", "Statistic", "Univariate"]

# Python 3.13 added defaults to typing.TypeVar. Keep the typing_extensions
# import for type checking while River supports Python 3.11 and 3.12.
if TYPE_CHECKING:
    from typing_extensions import TypeVar

    _OutT = TypeVar("_OutT", default=float)
    _ChainedOutT = TypeVar("_ChainedOutT", default=float)
else:
    from typing import TypeVar

    _OutT = TypeVar("_OutT")
    _ChainedOutT = TypeVar("_ChainedOutT")


class StateDeepCopy:
    def __set_name__(self, owner: type[Statistic], name: str) -> None:
        self.owner = owner

    def __get__(
        self, stat: Statistic | None, cls: type[Statistic]
    ) -> Callable[[dict[int, Any]], Statistic] | None:
        if stat is None:
            return None
        return stat._deepcopy_state if cls is self.owner else None


class Statistic(abc.ABC, base.Base, Generic[_OutT]):
    """A statistic."""

    # Define the format specification used for string representation.
    _fmt = ",.6f"  # Use commas to separate big numbers and show 6 decimals

    def _deepcopy_state(self, memo: dict[int, Any]) -> Statistic[_OutT]:
        result = object.__new__(type(self))
        memo[id(self)] = result
        state = copy.deepcopy(object.__getstate__(self), memo)
        attributes, slots = state if isinstance(state, tuple) else (state, None)
        if attributes:
            result.__dict__.update(attributes)
        if slots:
            for name, value in slots.items():
                setattr(result, name, value)
        return result

    @abc.abstractmethod
    def get(self) -> _OutT | None:
        """Return the current value of the statistic."""

    def __repr__(self) -> str:
        try:
            value = self.get()
        except NotImplementedError:
            value = None
        fmt_value = None if value is None else f"{value:{self._fmt}}".rstrip("0")
        return f"{self.__class__.__name__}: {fmt_value}"

    def __str__(self) -> str:
        return repr(self)

    # TODO: drop the casts once get() raises stats.NotEnoughSamples instead of returning None
    def __gt__(self, other: Statistic) -> bool:
        return cast(float, self.get()) > cast(float, other.get())


class Univariate(Statistic[_OutT]):
    """A univariate statistic measures a property of a variable."""

    @abc.abstractmethod
    def update(self, x: float) -> None:
        """Update the called instance."""

    @property
    def name(self) -> str:
        return self.__class__.__name__.lower()

    def __or__(self, other: Univariate[_ChainedOutT]) -> Link[_OutT, _ChainedOutT]:
        return Link(left=self, right=other)


class Link(Univariate[_ChainedOutT], Generic[_OutT, _ChainedOutT]):
    """A link joins two univariate statistics as a sequence.

    This can be used to pipe the output of one statistic to the input of another. This can be used,
    for instance, to calculate the mean of the variance of a variable. It can also be used to
    compute shifted statistics by piping statistics with an instance of `stats.Shift`.

    Note that a link is not meant to be instantiated via this class definition. Instead, users can
    link statistics together via the `|` operator.

    Parameters
    ----------
    left
    right
        The output from `left`'s `get` method is passed to `right`'s `update` method if `left`'s
        `get` method doesn't produce `None.`

    Examples
    --------
    >>> from river import stats
    >>> stat = stats.Shift(1) | stats.Mean()

    No values have been seen, therefore `get` defaults to the initial value of `stats.Mean`,
    which is 0.

    >>> stat.get()
    0.0

    Let us now call `update`.

    >>> stat.update(1)

    The output from `get` will still be 0. The reason is that `stats.Shift` has not enough
    values, and therefore outputs its default value, which is `None`. The `stats.Mean`
    instance is therefore not updated.

    >>> stat.get()
    0.0

    On the next call to `update`, the `stats.Shift` instance has seen enough values, and
    therefore the mean can be updated. The mean is therefore equal to 1, because that's the
    only value from the past.

    >>> stat.update(3)
    >>> stat.get()
    1.0

    On the subsequent call to update, the mean will be updated with the value 3.

    >>> stat.update(4)
    >>> stat.get()
    2.0

    Note that composing statistics returns a new statistic with its own name.

    >>> stat.name
    'mean_of_shift_1'

    """

    def __init__(self, left: Univariate[_OutT], right: Univariate[_ChainedOutT]) -> None:
        self.left = left
        self.right = right

    def update(self, x: Any) -> None:
        self.left.update(x)
        y = self.left.get()
        if y is not None:
            self.right.update(y)  # type: ignore[arg-type]

    def get(self) -> _ChainedOutT | None:
        return self.right.get()

    @property
    def name(self) -> str:
        return f"{self.right.name}_of_{self.left.name}"

    def __repr__(self) -> str:
        return repr(self.right)


class RollingUnivariate(Univariate[_OutT]):
    """A rolling univariate statistic measures a property of a variable over a window."""

    @property
    @abc.abstractmethod
    def window_size(self) -> int:
        """The size of the rolling window."""

    @property
    def name(self) -> str:
        return f"{super().name}_{self.window_size}"


class Bivariate(Statistic[_OutT]):
    """A bivariate statistic measures a relationship between two variables."""

    @abc.abstractmethod
    def update(self, x: float, y: float) -> None:
        """Update the called instance."""

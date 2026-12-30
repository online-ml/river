from __future__ import annotations

import collections
import datetime as dt
import heapq
import inspect
import warnings
from typing import Any, Final, Generic, Protocol, TypeVar, cast, overload, runtime_checkable


@runtime_checkable
class Rollable(Protocol):
    def update(self, *args: Any, **kwargs: Any) -> None: ...

    def revert(self, *args: Any, **kwargs: Any) -> None: ...


_T = TypeVar("_T", bound=Rollable, covariant=True)
_Rollable = TypeVar("_Rollable", bound=Rollable)
_TimeEntry = tuple[dt.datetime, int, tuple[Any, ...], dict[str, Any]]


# River 0.26.0 deprecated passing a pre-built instance to Rolling or TimeRolling.
_INSTANCE_DEPRECATION = (
    "Passing an instance to utils.{cls} is deprecated and will be removed in a future release. "
    "Pass the class and forward constructor kwargs instead, "
    "e.g. utils.{cls}(stats.Mean, {window_kw}=...) "
    "or utils.{cls}(stats.Var, {window_kw}=..., ddof=0)."
)


class BaseRolling(Generic[_T]):
    # Prevent __getattr__ from forwarding deepcopy to obj and losing the rolling window.
    __deepcopy__ = None

    def __init__(self, obj: _T) -> None:
        self.obj: Final[_T] = obj

    def __getattr__(self, name: str) -> object:
        # Only called when normal attribute lookup fails, so the fast path
        # (self.obj, self.window, etc.) never enters this method.
        # Guard against recursion during deepcopy/pickle when obj is not yet set.
        try:
            obj = object.__getattribute__(self, "obj")
        except AttributeError:
            raise AttributeError(name)
        return getattr(obj, name)

    def __getitem__(self, idx: Any) -> object:
        # Enable for when it needs, throws a runtime error as usual if tried on a type that can't.
        return self.obj[idx]  # type: ignore[index]

    def __repr__(self) -> str:
        return repr(self.obj)


class Rolling(BaseRolling[_T]):
    """A generic wrapper for performing rolling computations.

    This can be wrapped around any class whose instances implement both an ``update`` and a
    ``revert`` method. The wrapped class is instantiated internally; any extra keyword
    arguments are forwarded to its constructor. Inputs to ``update`` are stored in a queue,
    and elements of the queue are popped when the window is full.

    Parameters
    ----------
    cls
        A class whose instances implement ``update`` and ``revert``. Passing a pre-built
        instance is deprecated and will be removed in a future release.
    window_size
        Size of the window.
    **kwargs
        Forwarded to ``cls`` when instantiating the wrapped object.

    Examples
    --------
    For instance, here is how you can compute a rolling average over a window of size 3:

    >>> from river import stats, utils

    >>> X = [1, 3, 5, 7]
    >>> rmean = utils.Rolling(stats.Mean, window_size=3)

    >>> for x in X:
    ...     rmean.update(x)
    ...     print(rmean.get())
    1.0
    2.0
    3.0
    5.0

    Constructor arguments for the wrapped class are passed as keyword arguments:

    >>> rvar = utils.Rolling(stats.Var, window_size=3, ddof=0)

    """

    @overload
    def __init__(self, cls: type[_T], window_size: int, **kwargs: Any) -> None: ...
    @overload
    def __init__(self, cls: _T, window_size: int) -> None: ...
    def __init__(self, cls: type[_T] | _T, window_size: int, **kwargs: Any) -> None:
        if inspect.isclass(cls):
            obj = cls(**kwargs)
        else:
            if kwargs:
                raise TypeError(
                    "utils.Rolling received constructor kwargs alongside a pre-built instance. "
                    "Pass the class instead, e.g. utils.Rolling(stats.Var, window_size=..., ddof=0)."
                )
            warnings.warn(
                _INSTANCE_DEPRECATION.format(cls="Rolling", window_kw="window_size"),
                DeprecationWarning,
                stacklevel=2,
            )
            obj = cls
        if not isinstance(obj, Rollable):
            raise ValueError(f"{obj} does not satisfy the necessary protocol")
        super().__init__(cast(_T, obj))
        self._init_window(window_size)

    @classmethod
    def _from_obj(
        cls: type[Rolling[_Rollable]], obj: _Rollable, window_size: int
    ) -> Rolling[_Rollable]:
        wrapper = cls.__new__(cls)
        BaseRolling.__init__(wrapper, obj)
        wrapper._init_window(window_size)
        return wrapper

    def _init_window(self, window_size: int) -> None:
        self._window_size = window_size
        self.window: collections.deque[tuple[tuple[Any, ...], dict[str, Any]]] = collections.deque(
            maxlen=window_size
        )

    @property
    def window_size(self) -> int:
        return self._window_size

    def update(self, *args: Any, **kwargs: Any) -> None:
        window = self.window
        if len(window) == self._window_size:
            old = window[0]
            self.obj.revert(*old[0], **old[1])
        self.obj.update(*args, **kwargs)
        window.append((args, kwargs))


class TimeRolling(BaseRolling[_T]):
    """A generic wrapper for performing time rolling computations.

    This can be wrapped around any class whose instances implement both an ``update`` and a
    ``revert`` method. The wrapped class is instantiated internally; any extra keyword
    arguments are forwarded to its constructor. Inputs to ``update`` are stored in a queue,
    and elements of the queue are popped when they are too old.

    Parameters
    ----------
    cls
        A class whose instances implement ``update`` and ``revert``. Passing a pre-built
        instance is deprecated and will be removed in a future release.
    period
        A duration of time, expressed as a `datetime.timedelta`.
    **kwargs
        Forwarded to ``cls`` when instantiating the wrapped object.

    Examples
    --------
    For instance, here is how you can compute a rolling average over a period of 3 days:

    >>> from river import stats, utils

    >>> X = {
    ...     dt.datetime(2019, 1, 1): 1,
    ...     dt.datetime(2019, 1, 2): 5,
    ...     dt.datetime(2019, 1, 3): 9,
    ...     dt.datetime(2019, 1, 4): 13
    ... }

    >>> rmean = utils.TimeRolling(stats.Mean, period=dt.timedelta(days=3))
    >>> for t, x in X.items():
    ...     rmean.update(x, t=t)
    ...     print(rmean.get())
    1.0
    3.0
    5.0
    9.0

    """

    @overload
    def __init__(self, cls: type[_T], period: dt.timedelta, **kwargs: Any) -> None: ...
    @overload
    def __init__(self, cls: _T, period: dt.timedelta) -> None: ...
    def __init__(self, cls: type[_T] | _T, period: dt.timedelta, **kwargs: Any) -> None:
        if inspect.isclass(cls):
            obj = cls(**kwargs)
        else:
            if kwargs:
                raise TypeError(
                    "utils.TimeRolling received constructor kwargs alongside a pre-built instance. "
                    "Pass the class instead, e.g. utils.TimeRolling(stats.Var, period=..., ddof=0)."
                )
            warnings.warn(
                _INSTANCE_DEPRECATION.format(cls="TimeRolling", window_kw="period"),
                DeprecationWarning,
                stacklevel=2,
            )
            obj = cls
        if not isinstance(obj, Rollable):
            raise ValueError(f"{obj} does not satisfy the necessary protocol")
        super().__init__(cast(_T, obj))
        self._init_window(period)

    @classmethod
    def _from_obj(
        cls: type[TimeRolling[_Rollable]], obj: _Rollable, period: dt.timedelta
    ) -> TimeRolling[_Rollable]:
        wrapper = cls.__new__(cls)
        BaseRolling.__init__(wrapper, obj)
        wrapper._init_window(period)
        return wrapper

    def _init_window(self, period: dt.timedelta) -> None:
        self.period = period
        self._heap: list[_TimeEntry] = []
        self._sequence = 0
        self._latest = dt.datetime(1, 1, 1)

    def update(self, *args: Any, t: dt.datetime, **kwargs: Any) -> None:
        obj = self.obj
        obj.update(*args, **kwargs)
        advances = t > self._latest
        self._sequence -= 1
        heap = self._heap
        heapq.heappush(heap, (t, self._sequence, args, kwargs))
        if advances:
            self._latest = t
            cutoff = t - self.period
            while heap and heap[0][0] <= cutoff:
                _, _, old_args, old_kwargs = heap[0]
                obj.revert(*old_args, **old_kwargs)
                heapq.heappop(heap)

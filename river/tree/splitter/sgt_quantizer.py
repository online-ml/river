from __future__ import annotations

import math
import typing
from bisect import bisect_right
from functools import cached_property

from river import stats

from ..utils import GradHess, GradHessStats
from .base import Quantizer


class DynamicQuantizer(Quantizer):
    """Adapted version of the Quantizer Observer (QO)[^1] that is applied to Stochastic Gradient
    Trees (SGT).

    This feature quantizer starts by partitioning the inputs using the passed `radius` value.
    As more splits are created in the SGTs, new feature quantizers will use `std * std_prop` as
    the quantization radius. In the expression, `std` represents the standard deviation of the
    input data, which is calculated incrementally.

    Parameters
    ----------
    radius
        The initial quantization radius.
    std_prop
        The proportion of the standard deviation that is going to be used to define the radius
        value for new quantizer instances following the initial one.

    References
    ----------
    [^1]: Mastelini, S.M. and de Leon Ferreira, A.C.P., 2021. Using dynamical quantization
    to perform split attempts in online tree regressors. Pattern Recognition Letters.
    """

    def __init__(self, radius: float = 0.5, std_prop: float = 0.25) -> None:
        super().__init__()
        self.radius = radius
        self.std_prop = std_prop

        self.feat_var = stats.Var()
        self.hash: dict[int, GradHessStats] = {}

    def update(self, x_val: float, gh: GradHess, w: float) -> None:
        self.feat_var.update(x_val, w)

        index = math.floor(x_val / self.radius)
        if index in self.hash:
            self.hash[index].update(gh, w)
        else:
            ghs = GradHessStats()
            ghs.update(gh, w)
            self.hash[index] = ghs

    def __len__(self) -> int:
        return len(self.hash)

    def __getitem__(self, k: int) -> typing.Any:
        return self.hash[k]

    def __iter__(self) -> typing.Iterator[tuple[float, GradHessStats]]:
        for k in sorted(self.hash):
            yield self.radius * (k + 1), self.hash[k]

    def _get_params(self) -> dict[str, typing.Any]:
        params = super()._get_params()
        new_radius = self.std_prop * math.sqrt(self.feat_var.get())

        if new_radius > 0:
            params["radius"] = new_radius

        return params


class StaticQuantizer(Quantizer):
    """Quantization strategy originally used in Stochastic Gradient Trees (SGT)[^1].

    Firstly, a buffer of size `warm_start` is stored. The data stored in the buffer is then used
    to quantize the input feature into `n_bins` intervals. These intervals will be replicated
    to every new quantizer. Feature values lying outside of the limits defined by the initial
    buffer will be mapped to the head or tail of the list of intervals.

    Parameters
    ----------
    n_bins
        The number of bins (intervals) to divide the input feature.
    warm_start
        The number of observations used to initialize the quantization intervals.
    buckets
        This parameter is only used internally by the quantizer, so it must not be set.
        Once the intervals are defined, new instances of this quantizer will receive the
        quantization information via this parameter.

    References
    ----------
    [^1]: Gouk, H., Pfahringer, B., & Frank, E. (2019, October). Stochastic Gradient Trees.
    In Asian Conference on Machine Learning (pp. 1094-1109).

    """

    def __init__(
        self,
        n_bins: int = 64,
        warm_start: int = 100,
        *,
        buckets: list[tuple[tuple[float, float], GradHessStats]] | None = None,
    ) -> None:
        super().__init__()

        self.n_bins = n_bins
        self.warm_start = warm_start
        self.buckets = buckets
        self._buffer: list[tuple[float, GradHess, float]] | None = [] if buckets is None else None

    @cached_property
    def _thresholds(self) -> list[float] | None:
        # River 0.27.0 checkpoints made before threshold caching can rebuild the
        # threshold list from the saved bucket bounds.
        if self.buckets:
            low, high = self.buckets[0][0]
            if low != high:
                return [bounds[1] for bounds, _ in self.buckets[:-1]]
        return None

    def _set_buckets(self, low: float, high: float) -> None:
        if low == high:
            self.buckets = [((low, high), GradHessStats())]
            return

        width = (high - low) / self.n_bins
        if math.isfinite(width):
            thresholds = [low + i * width for i in range(1, self.n_bins)]
        else:
            fractions = (i / self.n_bins for i in range(1, self.n_bins))
            thresholds = [(1 - fraction) * low + fraction * high for fraction in fractions]
        if thresholds and thresholds[0] <= low:
            first = math.nextafter(low, high)
            thresholds = [max(first, threshold) for threshold in thresholds]

        self._thresholds = thresholds
        splits = [-math.inf, *thresholds, math.inf]
        self.buckets = [((splits[i], splits[i + 1]), GradHessStats()) for i in range(self.n_bins)]

    def _warm_up(self, x_val: float, gh: GradHess, w: float) -> None:
        buffer = self._buffer
        assert buffer is not None
        buffer.append((x_val, gh, w))
        if len(buffer) < self.warm_start:
            return

        low = min(value for value, _, _ in buffer)
        high = max(value for value, _, _ in buffer)
        self._set_buckets(low, high)
        buckets = self.buckets
        assert buckets is not None
        thresholds = self._thresholds or ()
        for value, gradients, weight in buffer:
            buckets[bisect_right(thresholds, value)][1].update(gradients, weight)
        self._buffer = None

    def update(self, x_val: float, gh: GradHess, w: float) -> None:
        buckets = self.buckets
        if buckets is None:
            self._warm_up(x_val, gh, w)
            return

        thresholds = self._thresholds
        if thresholds is None:
            (constant, _), stats = buckets[0]
            if x_val == constant:
                stats.update(gh, w)
                return

            self._set_buckets(min(constant, x_val), max(constant, x_val))
            buckets = self.buckets
            thresholds = self._thresholds
            assert buckets is not None and thresholds is not None
            pos = bisect_right(thresholds, constant)
            buckets[pos] = (buckets[pos][0], stats)

        buckets[bisect_right(thresholds, x_val)][1].update(gh, w)

    def __len__(self) -> int:
        if self.buckets:
            return len(self.buckets)
        return 0

    def __iter__(self) -> typing.Iterator[tuple[float, GradHessStats]]:
        if self.buckets is None:
            return

        for x_range, ghs in self.buckets:
            if ghs.total_weight == 0:
                continue
            yield x_range[1], ghs

    def _get_params(self) -> dict[str, typing.Any]:
        params = super()._get_params()

        if self._thresholds is None or self.buckets is None:
            params["buckets"] = None
        else:
            params["buckets"] = [(bounds, GradHessStats()) for bounds, _ in self.buckets]
        return params

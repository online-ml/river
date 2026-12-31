from __future__ import annotations

import functools
import importlib.util
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    from pandas._libs.missing import NAType
    from pandas._typing import Scalar
    from scipy import sparse

    class _PandasArrays(typing.Protocol):
        SparseArray: type[pd.arrays.SparseArray]

    class _Pandas(typing.Protocol):
        DataFrame: type[pd.DataFrame]
        Series: type[pd.Series]
        Index: type[pd.Index]
        MultiIndex: type[pd.MultiIndex]
        SparseDtype: type[pd.SparseDtype]
        NA: NAType

        @property
        def arrays(self) -> _PandasArrays: ...

        @typing.overload
        def notna(self, obj: NDArray[typing.Any], /) -> NDArray[np.bool_]: ...

        @typing.overload
        def notna(self, obj: Scalar | NAType | None, /) -> bool: ...

    class _SparseFrameAccessor(typing.Protocol):
        def to_coo(self) -> sparse.coo_matrix: ...

    class _SparseFrameConstructor(typing.Protocol):
        def from_spmatrix(
            self, data: sparse.spmatrix, *, index: pd.Index, columns: Sequence[str]
        ) -> pd.DataFrame: ...


PANDAS_INSTALLED = importlib.util.find_spec("pandas") is not None


@functools.cache
def import_pandas() -> _Pandas:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "`pandas` is required for this operation. "
            'Install it with `pip install "river[pandas]"` (or `uv add "river[pandas]"`).'
        ) from exc
    return pd


def sparse_frame_to_coo(frame: pd.DataFrame) -> sparse.coo_matrix:
    return typing.cast("_SparseFrameAccessor", frame.sparse).to_coo()


def sparse_frame_from_matrix(
    matrix: sparse.spmatrix, *, index: pd.Index, columns: Sequence[str]
) -> pd.DataFrame:
    accessor = typing.cast("_SparseFrameConstructor", import_pandas().DataFrame.sparse)
    return accessor.from_spmatrix(matrix, index=index, columns=columns)

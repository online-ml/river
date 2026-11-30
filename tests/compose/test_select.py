from __future__ import annotations

import typing

import pytest

from river import compose, utils

if typing.TYPE_CHECKING:
    from tests.frames import FrameBackend


@pytest.mark.parametrize(("n_rows", "n_columns"), [(2, 2), (0, 2), (2, 0), (0, 0)])
def test_empty_select_preserves_batch_rows(
    frame_backend: FrameBackend, n_rows: int, n_columns: int
) -> None:
    frame = utils.dataframe.into_frame(frame_backend.frame({"x": [1, 2], "y": [3, 4]}))
    X = frame.head(n_rows).drop(frame.columns[n_columns:]).to_native()
    if frame_backend.name == "polars" and n_rows:
        pl = pytest.importorskip("polars")
        if pl.DataFrame([{}] * n_rows).height == 0:
            if not n_columns:
                pytest.skip("This Polars version cannot create a nonempty frame with no columns.")
            with pytest.raises(NotImplementedError, match="cannot preserve rows"):
                compose.Select().transform_many(X)
            return

    selected = compose.Select().transform_many(X)

    assert type(selected) is type(X)
    assert utils.dataframe.into_frame(selected).shape == (n_rows, 0)


def test_empty_select_preserves_pandas_index() -> None:
    pd = pytest.importorskip("pandas")
    index = pd.Index([17, 11, 17], name="sample")
    X = pd.DataFrame({"x": [1, 2, 3]}, index=index)

    selected = compose.Select().transform_many(X)

    assert selected.shape == (3, 0)
    pd.testing.assert_index_equal(selected.index, index)

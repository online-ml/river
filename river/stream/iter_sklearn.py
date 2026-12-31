from __future__ import annotations

import typing

from river import base, stream, utils

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    class _Dataset(typing.Protocol):
        @property
        def data(self) -> typing.Any: ...
        @property
        def target(self) -> typing.Any: ...

    class _Options(typing.TypedDict, total=False):
        feature_names: Sequence[base.typing.FeatureName] | None
        target_names: Sequence[base.typing.FeatureName] | None
        shuffle: bool
        seed: int | None
        chunk_size: int

    class _Params(_Options):
        X: typing.Any
        y: typing.Any


def iter_sklearn_dataset(
    dataset: _Dataset, **kwargs: typing.Unpack[_Options]
) -> base.typing.Stream:
    """Iterate rows from one of the datasets provided by scikit-learn.

    This allows you to use any dataset from [scikit-learn's `datasets` module](https://scikit-learn.org/stable/modules/classes.html#module-sklearn.datasets). For instance, you can use the `fetch_openml` function to get access to all of the
    datasets from the OpenML website.

    Parameters
    ----------
    dataset
        A scikit-learn dataset.
    kwargs
        Extra keyword arguments are passed to the underlying call to `stream.iter_array`.

    Examples
    --------
    >>> import pprint
    >>> from sklearn import datasets
    >>> from river import stream

    >>> dataset = datasets.load_diabetes()

    >>> for xi, yi in stream.iter_sklearn_dataset(dataset):
    ...     pprint.pprint(xi)
    ...     print(yi)
    ...     break
    {'age': 0.038075906433423026,
     'bmi': 0.061696206518683294,
     'bp': 0.0218723855140367,
     's1': -0.04422349842444599,
     's2': -0.03482076283769895,
     's3': -0.04340084565202491,
     's4': -0.002592261998183278,
     's5': 0.019907486170462722,
     's6': -0.01764612515980379,
     'sex': 0.05068011873981862}
    151.0

    """
    if utils.pandas.PANDAS_INSTALLED and isinstance(
        dataset.data, utils.pandas.import_pandas().DataFrame
    ):
        frame_params: dict[str, typing.Any] = {**kwargs, "X": dataset.data, "y": dataset.target}
        yield from stream.iter_frame(**frame_params)
    else:
        params: _Params = {**kwargs, "X": dataset.data, "y": dataset.target}
        params["feature_names"] = getattr(dataset, "feature_names", params.get("feature_names"))
        yield from stream.iter_array(**params)

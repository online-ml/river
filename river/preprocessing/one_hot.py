from __future__ import annotations

import collections
import typing

import narwhals.stable.v2 as nw
import numpy as np

from river import base, utils

if typing.TYPE_CHECKING:
    import pandas as pd
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

__all__ = ["OneHotEncoder"]

_MISSING_CATEGORY = "<NA>"
_FeatureName = typing.TypeVar("_FeatureName", bound=base.typing.FeatureName)
_FeatureValue = typing.Hashable | list[typing.Any] | set[typing.Any]


def _is_missing(value: typing.Hashable) -> bool:
    if value is None:
        return True
    try:
        unequal = value != value
        return unequal is value or bool(unequal)
    except (TypeError, ValueError):
        return False


class OneHotEncoder(base.Transformer):
    """One-hot encoding.

    This transformer will encode every feature it is provided with.
    If a list or set is provided, this transformer will encode every entry in the list/set.
    You can apply it to a subset of features by composing it
     with `compose.Select` or `compose.SelectType`.

    Parameters
    ----------
    categories
        Categories (unique values) per feature:
            `None` : Determine categories automatically from the training data.

            dict of sets : Expected categories for each feature. The outer dict maps each feature
            to the set of category values to encode.

        The used categories can be found in the `values` attribute.
    drop_zeros
        Whether or not 0s should be made explicit or not.
    drop_first
        Whether to get `k - 1` dummies out of `k` categorical levels by removing the first key.
        This is useful in some statistical models where perfectly collinear features cause
        problems.

    Attributes
    ----------
    values
        A dict of sets. Maps each feature to the set of category values seen during training
        (or the categories provided explicitly).

    Examples
    --------
    Let us first create an example dataset.

    >>> from pprint import pprint
    >>> import random
    >>> import string

    >>> random.seed(42)
    >>> alphabet = list(string.ascii_lowercase)
    >>> X = [
    ...     {
    ...         'c1': random.choice(alphabet),
    ...         'c2': random.choice(alphabet),
    ...     }
    ...     for _ in range(4)
    ... ]
    >>> pprint(X)
    [{'c1': 'u', 'c2': 'd'},
     {'c1': 'a', 'c2': 'x'},
     {'c1': 'i', 'c2': 'h'},
     {'c1': 'h', 'c2': 'e'}]

    We can now apply one-hot encoding. All the provided are one-hot encoded, there is therefore
    no need to specify which features to encode.

    >>> from river import preprocessing

    >>> oh = preprocessing.OneHotEncoder()
    >>> for x in X[:2]:
    ...     oh.learn_one(x)
    ...     pprint(oh.transform_one(x))
    {'c1_u': 1, 'c2_d': 1}
    {'c1_a': 1, 'c1_u': 0, 'c2_d': 0, 'c2_x': 1}

    The `drop_zeros` parameter can be set to `True` if you don't want the past features to be included
    in the output. Otherwise, all the past features will be included in the output.

    >>> oh = preprocessing.OneHotEncoder(drop_zeros=True)
    >>> for x in X:
    ...     oh.learn_one(x)
    ...     pprint(oh.transform_one(x))
    {'c1_u': 1, 'c2_d': 1}
    {'c1_a': 1, 'c2_x': 1}
    {'c1_i': 1, 'c2_h': 1}
    {'c1_h': 1, 'c2_e': 1}

    You can encode only `k - 1` features out of `k` by setting `drop_first` to `True`.

    >>> oh = preprocessing.OneHotEncoder(drop_first=True, drop_zeros=True)
    >>> for x in X:
    ...     oh.learn_one(x)
    ...     pprint(oh.transform_one(x))
    {'c2_d': 1}
    {'c2_x': 1}
    {'c1_i': 1, 'c2_h': 1}
    {'c1_h': 1, 'c2_e': 1}

    Like in `scikit-learn`, you can also specify the expected categories manually.
    This is handy when you want to constrain category encoding space
    to e.g. top 20% most popular category values you've picked in advance.

    >>> categories = {'c1': {'a', 'h'}, 'c2': {'x', 'e'}}
    >>> oh = preprocessing.OneHotEncoder(categories=categories)
    >>> for x in X:
    ...     oh.learn_one(x)
    ...     pprint(oh.transform_one(x))
    {'c1_a': 0, 'c1_h': 0, 'c2_e': 0, 'c2_x': 0}
    {'c1_a': 1, 'c1_h': 0, 'c2_e': 0, 'c2_x': 1}
    {'c1_a': 0, 'c1_h': 0, 'c2_e': 0, 'c2_x': 0}
    {'c1_a': 0, 'c1_h': 1, 'c2_e': 1, 'c2_x': 0}

    >>> for key in sorted(oh.values.keys()):
    ...     print(key)
    ...     print(sorted(oh.values[key]))
    c1
    ['a', 'h']
    c2
    ['e', 'x']

    A subset of the features can be one-hot encoded by piping a `compose.Select` into the
    `OneHotEncoder`.

    >>> from river import compose

    >>> pp = compose.Select('c1') | preprocessing.OneHotEncoder()

    >>> for x in X:
    ...     pp.learn_one(x)
    ...     pprint(pp.transform_one(x))
    {'c1_u': 1}
    {'c1_a': 1, 'c1_u': 0}
    {'c1_a': 0, 'c1_i': 1, 'c1_u': 0}
    {'c1_a': 0, 'c1_h': 1, 'c1_i': 0, 'c1_u': 0}

    You can preserve the `c2` feature by using a union:

    >>> pp = compose.Select('c1') | preprocessing.OneHotEncoder()
    >>> pp += compose.Select('c2')

    >>> for x in X:
    ...     pp.learn_one(x)
    ...     pprint(pp.transform_one(x))
    {'c1_u': 1, 'c2': 'd'}
    {'c1_a': 1, 'c1_u': 0, 'c2': 'x'}
    {'c1_a': 0, 'c1_i': 1, 'c1_u': 0, 'c2': 'h'}
    {'c1_a': 0, 'c1_h': 1, 'c1_i': 0, 'c1_u': 0, 'c2': 'e'}

    Similar to the above examples, we can also pass values as a list. This will one-hot
    encode all of the entries individually.

    >>> X = [{'c1': ['u', 'a'], 'c2': ['d']},
    ...     {'c1': ['a', 'b'], 'c2': ['x']},
    ...     {'c1': ['i'], 'c2': ['h', 'z']},
    ...     {'c1': ['h', 'b'], 'c2': ['e']}]

    >>> oh = preprocessing.OneHotEncoder(drop_zeros=True)
    >>> for x in X:
    ...     oh.learn_one(x)
    ...     pprint(oh.transform_one(x))
    {'c1_a': 1, 'c1_u': 1, 'c2_d': 1}
    {'c1_a': 1, 'c1_b': 1, 'c2_x': 1}
    {'c1_i': 1, 'c2_h': 1, 'c2_z': 1}
    {'c1_b': 1, 'c1_h': 1, 'c2_e': 1}

    Processing mini-batches is also possible.

    >>> from pprint import pprint
    >>> import random
    >>> import string
    >>> import pandas as pd

    >>> random.seed(42)
    >>> alphabet = list(string.ascii_lowercase)
    >>> X = pd.DataFrame(
    ...     {
    ...         'c1': random.choice(alphabet),
    ...         'c2': random.choice(alphabet),
    ...     }
    ...     for _ in range(3)
    ... )
    >>> X
      c1 c2
    0  u  d
    1  a  x
    2  i  h

    >>> oh = preprocessing.OneHotEncoder(drop_zeros=True)
    >>> df = oh.transform_many(X)
    >>> df.sort_index(axis="columns")
       c1_a  c1_i  c1_u  c2_d  c2_h  c2_x
    0     0     0     1     1     0     0
    1     1     0     0     0     0     1
    2     0     1     0     0     1     0

    >>> oh = preprocessing.OneHotEncoder(drop_zeros=True, drop_first=True)
    >>> df = oh.transform_many(X)
    >>> df.sort_index(axis="columns")
       c1_i  c1_u  c2_d  c2_h  c2_x
    0     0     1     1     0     0
    1     0     0     0     0     1
    2     1     0     0     1     0

    Here's an example where the zeros are kept:

    >>> oh = preprocessing.OneHotEncoder(drop_zeros=False)
    >>> X_init = pd.DataFrame([{"c1": "Oranges", "c2": "Apples"}])
    >>> oh.learn_many(X_init)
    >>> oh.learn_many(X)

    >>> df = oh.transform_many(X)
    >>> df.sort_index(axis="columns")
       c1_Oranges  c1_a  c1_i  c1_u  c2_Apples  c2_d  c2_h  c2_x
    0           0     0     0     1          0     1     0     0
    1           0     1     0     0          0     0     0     1
    2           0     0     1     0          0     0     1     0

    >>> df.dtypes.sort_index()
    c1_Oranges    Sparse[uint8, 0]
    c1_a          Sparse[uint8, 0]
    c1_i          Sparse[uint8, 0]
    c1_u          Sparse[uint8, 0]
    c2_Apples     Sparse[uint8, 0]
    c2_d          Sparse[uint8, 0]
    c2_h          Sparse[uint8, 0]
    c2_x          Sparse[uint8, 0]
    dtype: object

    Explicit categories:

    >>> oh = preprocessing.OneHotEncoder(categories=categories)


    >>> oh.learn_many(X)
    >>> df = oh.transform_many(X)
    >>> df.sort_index(axis="columns")
       c1_a  c1_h  c2_e  c2_x
    0     0     0     0     0
    1     1     0     0     1
    2     0     0     0     0

    """

    def __init__(
        self,
        categories: dict[base.typing.FeatureName, set[typing.Hashable]] | None = None,
        drop_zeros: bool = False,
        drop_first: bool = False,
    ) -> None:
        self.drop_zeros = drop_zeros
        self.drop_first = drop_first
        self.categories = categories
        self.values: (
            collections.defaultdict[base.typing.FeatureName, set[typing.Hashable]]
            | dict[base.typing.FeatureName, set[typing.Hashable]]
        )
        self._zero_dict: dict[str, int] = {}

        if self.categories is None:
            self.values = collections.defaultdict(set)
        else:
            self.values = {
                feature: {
                    _MISSING_CATEGORY
                    if not isinstance(value, str) and _is_missing(value)
                    else value
                    for value in categories
                }
                for feature, categories in self.categories.items()
            }
            if not self.drop_zeros:
                self._zero_dict = {f"{i}_{v}": 0 for i, vals in self.values.items() for v in vals}

    def learn_one(self, x: typing.Mapping[_FeatureName, _FeatureValue]) -> None:
        # NOTE: assume if category mappings are explicitly provided,
        # they're intended to be kept fixed.
        if self.categories is None:
            values = self.values
            zero_dict = self._zero_dict
            for i, xi in x.items():
                vi = values[i]
                if isinstance(xi, (list, set)):
                    for xj in xi:
                        if xj in vi:
                            continue
                        if not isinstance(xj, str) and _is_missing(xj):
                            xj = _MISSING_CATEGORY
                        if xj not in vi:
                            vi.add(xj)
                            if not self.drop_zeros:
                                zero_dict[f"{i}_{xj}"] = 0
                else:
                    if xi not in vi:
                        if not isinstance(xi, str) and _is_missing(xi):
                            xi = _MISSING_CATEGORY
                        if xi not in vi:
                            vi.add(xi)
                            if not self.drop_zeros:
                                zero_dict[f"{i}_{xi}"] = 0

    def transform_one(
        self,
        x: typing.Mapping[_FeatureName, _FeatureValue],
        y: typing.Any = None,
    ) -> dict[str, int]:
        oh = {} if self.drop_zeros else self._zero_dict.copy()

        # Add 1
        # NOTE: assume if category mappings are explicitly provided,
        # no other category values are allowed for output. Aligns with `sklearn` behavior.
        if self.categories is None:
            for i, xi in x.items():
                if isinstance(xi, (list, set)):
                    for xj in xi:
                        if not isinstance(xj, str) and _is_missing(xj):
                            xj = _MISSING_CATEGORY
                        oh[f"{i}_{xj}"] = 1
                else:
                    if not isinstance(xi, str) and _is_missing(xi):
                        xi = _MISSING_CATEGORY
                    oh[f"{i}_{xi}"] = 1
        else:
            values = self.values
            for i, xi in x.items():
                vi = values[i]
                if isinstance(xi, (list, set)):
                    for xj in xi:
                        if not isinstance(xj, str) and _is_missing(xj):
                            xj = _MISSING_CATEGORY
                        if xj in vi:
                            oh[f"{i}_{xj}"] = 1
                else:
                    if not isinstance(xi, str) and _is_missing(xi):
                        xi = _MISSING_CATEGORY
                    if xi in vi:
                        oh[f"{i}_{xi}"] = 1

        if self.drop_first:
            first = self._first_category(set(oh) | self._seen_columns())
            if first is not None:
                oh.pop(first, None)

        return oh

    def learn_many(self, X: IntoDataFrame) -> None:
        # NOTE: assume if category mappings are explicitly provided,
        # they're intended to be kept fixed.
        if self.categories is None:
            values = self.values
            zero_dict = self._zero_dict
            X_nw = utils.dataframe.into_frame(X)
            schema = X_nw.schema
            for col in X_nw.columns:
                vi = values[col]
                series = X_nw[col]
                if schema[col].is_float():
                    series = series.fill_nan(None)
                if series.is_null().any() and _MISSING_CATEGORY not in vi:
                    vi.add(_MISSING_CATEGORY)
                    if not self.drop_zeros:
                        zero_dict[f"{col}_{_MISSING_CATEGORY}"] = 0
                for v in series.drop_nulls().unique():
                    if v not in vi:
                        vi.add(v)
                        if not self.drop_zeros:
                            zero_dict[f"{col}_{v}"] = 0

    def transform_many(self, X: IntoDataFrameT) -> IntoDataFrameT:
        """One-hot encode a mini-batch of features.

        Parameters
        ----------
        X
            A dataframe where each column is a categorical feature.

        """
        X_nw = utils.dataframe.into_frame(X)
        native = self._transform_many_narwhals(X_nw)
        if X_nw.implementation.is_pandas():
            pandas = utils.pandas.import_pandas()
            pandas_frame = typing.cast("pd.DataFrame", native)
            for col in pandas_frame.columns:
                pandas_frame[col] = pandas.arrays.SparseArray(
                    pandas_frame[col], dtype=np.dtype("uint8")
                )
        return native

    def _seen_columns(self) -> set[str]:
        """Create a dummy name for every category learned or configured so far.

        The dummy names take the form `<feature>_<value>`.
        """
        return {f"{col}_{val}" for col, vals in self.values.items() for val in vals}

    @staticmethod
    def _first_category(columns: typing.Iterable[str]) -> str | None:
        return min(
            (col for col in columns if not col.endswith(f"_{_MISSING_CATEGORY}")), default=None
        )

    def _transform_many_narwhals(self, X_nw: nw.DataFrame[IntoDataFrameT]) -> IntoDataFrameT:
        columns = X_nw.columns
        schema = X_nw.schema

        dummy_frames: list[nw.DataFrame[IntoDataFrameT]] = []
        for col in columns:
            dtype = schema[col]
            series = X_nw[col].fill_nan(None) if dtype.is_float() else X_nw[col]
            string_category = dtype == nw.String or dtype == nw.Categorical
            if dtype == nw.Categorical:
                series = series.cast(nw.String)
            if string_category:
                series = series.fill_null(_MISSING_CATEGORY)
            dummies = series.to_dummies(separator="_")
            null_col = f"{col}_null"
            if not string_category and null_col in dummies.columns:
                dummies = dummies.rename({null_col: f"{col}_{_MISSING_CATEGORY}"})
            dummy_frames.append(typing.cast("nw.DataFrame[IntoDataFrameT]", dummies))
        all_dummies: nw.DataFrame[IntoDataFrameT] = nw.concat(dummy_frames, how="horizontal")
        present = set(all_dummies.columns)
        seen_in_the_past = self._seen_columns()

        # NOTE: assume if category mappings are explicitly provided, no other category values are
        # allowed for output. Aligns with `sklearn` behavior.
        keep = (present & seen_in_the_past) if self.categories is not None else set(present)
        if not self.drop_zeros:
            # Pad with the categories seen during past `learn_many` calls (zero columns).
            keep |= seen_in_the_past

        to_add = keep - present
        zero_dtype = all_dummies.schema[all_dummies.columns[0]] if all_dummies.columns else nw.Int64
        oh = all_dummies.with_columns(
            [nw.lit(0, dtype=zero_dtype).alias(col) for col in sorted(to_add)]
        )

        final_columns = sorted(keep)
        if self.drop_first:
            first = self._first_category(final_columns)
            if first is not None:
                final_columns.remove(first)

        return oh.select(final_columns).to_native()

    @classmethod
    def _unit_test_params(cls) -> typing.Iterator[dict[str, typing.Any]]:
        for categories in (None, {"color": {"blue", "red"}}):
            for drop_first in (False, True):
                for drop_zeros in (False, True):
                    yield {
                        "categories": categories,
                        "drop_first": drop_first,
                        "drop_zeros": drop_zeros,
                    }

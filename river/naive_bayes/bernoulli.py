from __future__ import annotations

import collections
import math
import typing
from collections.abc import Mapping

import numpy as np
from scipy import sparse

from river import utils
from river.base.typing import ClfTarget, FeatureName

from . import base

if typing.TYPE_CHECKING:
    import pandas as pd

__all__ = ["BernoulliNB"]


class BernoulliNB(base.BaseNB["pd.DataFrame"]):
    """Bernoulli Naive Bayes.

    Bernoulli Naive Bayes model learns from occurrences between features such as word
    counts and discrete classes. The input vector must contain positive values, such as
    counts or TF-IDF values.

    Parameters
    ----------
    alpha
        Additive (Laplace/Lidstone) smoothing parameter (use 0 for no smoothing).
    true_threshold
        Threshold for binarizing (mapping to booleans) features.

    Attributes
    ----------
    class_counts : collections.Counter
        Number of times each class has been seen.
    feature_counts : collections.defaultdict
        Total frequencies per feature and class.

    Examples
    --------
    >>> import pandas as pd
    >>> from river import compose
    >>> from river import feature_extraction
    >>> from river import naive_bayes

    >>> docs = [
    ...     ("Chinese Beijing Chinese", "yes"),
    ...     ("Chinese Chinese Shanghai", "yes"),
    ...     ("Chinese Macao", "yes"),
    ...     ("Tokyo Japan Chinese", "no")
    ... ]

    >>> model = compose.Pipeline(
    ...     ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
    ...     ("nb", naive_bayes.BernoulliNB(alpha=1))
    ... )

    >>> for sentence, label in docs:
    ...     model.learn_one(sentence, label)

    >>> model["nb"].p_class("yes")
    0.75
    >>> model["nb"].p_class("no")
    0.25

    >>> model.predict_proba_one("test")
    {'yes': 0.883..., 'no': 0.116...}

    >>> model.predict_one("test")
    'yes'

    You can train the model and make predictions in mini-batch mode using the class methods
    `learn_many` and `predict_many`.

    >>> df_docs = pd.DataFrame(docs, columns = ["docs", "y"])

    >>> X = pd.Series([
    ...    "Chinese Beijing Chinese",
    ...    "Chinese Chinese Shanghai",
    ...    "Chinese Macao",
    ...    "Tokyo Japan Chinese"
    ... ])

    >>> y = pd.Series(["yes", "yes", "yes", "no"])

    >>> model = compose.Pipeline(
    ...     ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
    ...     ("nb", naive_bayes.BernoulliNB(alpha=1))
    ... )

    >>> model.learn_many(X, y)

    >>> unseen = pd.Series(["Taiwanese Taipei", "Chinese Shanghai"])

    >>> model.predict_proba_many(unseen)
             no       yes
    0  0.116846  0.883154
    1  0.047269  0.952731

    >>> model.predict_many(unseen).tolist()
    ['yes', 'yes']

    References
    ----------
    [^1]: [The Bernoulli model](https://nlp.stanford.edu/IR-book/html/htmledition/the-bernoulli-model-1.html)

    """

    def __init__(self, alpha: float = 1.0, true_threshold: float = 0.0):
        self.alpha = alpha
        self.true_threshold = true_threshold
        self.class_counts: collections.Counter[ClfTarget] = collections.Counter()
        self.feature_counts: collections.defaultdict[
            FeatureName, collections.Counter[ClfTarget]
        ] = collections.defaultdict(collections.Counter)

    def learn_one(self, x: dict[FeatureName, float], y: ClfTarget) -> None:
        """Update the model with a single observation.

        Parameters
        ----------
        x
            Dictionary of term frequencies.
        y
            Target class.

        """
        self.class_counts.update((y,))

        for i, xi in x.items():
            self.feature_counts[i].update({y: xi > self.true_threshold})

    def p_feature_given_class(self, f: FeatureName, c: ClfTarget) -> float:
        counts: Mapping[ClfTarget, int] = self.feature_counts.get(f) or {}
        num = counts.get(c, 0.0) + self.alpha
        den = self.class_counts[c] + self.alpha * 2
        return num / den

    def p_class(self, c: ClfTarget) -> float:
        return self.class_counts[c] / sum(self.class_counts.values())

    def p_class_many(self) -> pd.DataFrame:
        return base.from_dict(self.class_counts).T[list(self.class_counts.keys())] / sum(
            self.class_counts.values()
        )

    def joint_log_likelihood(self, x: dict[FeatureName, float]) -> dict[ClfTarget, float]:
        """Compute the joint log likelihood of input features.

        Parameters
        ----------
        x
            Dictionary of term frequencies.

        Returns
        -------
        Mapping between classes and joint log likelihood.

        """
        return {
            c: math.log(self.p_class(c))
            + sum(
                map(
                    math.log,
                    (
                        10e-10 + self.p_feature_given_class(f, c)
                        if f in x and x[f] > self.true_threshold
                        else 10e-10 + (1.0 - self.p_feature_given_class(f, c))
                        for f in self.feature_counts
                    ),
                )
            )
            for c in self.class_counts
        }

    def learn_many(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Learn from a batch of count vectors.

        Parameters
        ----------
        X
            Count vectors.
        y
            Target classes.

        """
        # One hot encode y and convert it into sparse matrix
        targets = base.one_hot_encode(y)
        columns, classes = X.columns, targets.columns
        y_one_hot = sparse.csc_matrix(utils.pandas.sparse_frame_to_coo(targets)).T

        self.class_counts.update(
            {c: count.item() for c, count in zip(classes, y_one_hot.sum(axis=1))}
        )

        fc = y_one_hot @ self._binarize(X, is_sparse=hasattr(X, "sparse"))

        # Update the defaultdict feature counts by slicing the sparse matrix per row.
        # Each row of y @ X correspond to a class and each column to a token.
        for c, i in zip(classes, range(fc.shape[0])):
            if sparse.issparse(fc):
                row = typing.cast("sparse.csr_matrix", fc)[i]
                counts = {c: {columns[int(f)]: count for f, count in zip(row.indices, row.data)}}

            else:
                counts = {c: {f: count for f, count in zip(columns, fc[i])}}

            # Transform {classe_i: {token_1: f_1, ... token_n: f_n}} into:
            # [{token_1: {classe_i: f_1}},.. {token_n: {class_i: f_n}}]
            for dict_count in [
                {token: {c: f} for token, f in frequencies.items()}
                for c, frequencies in counts.items()
            ]:
                for f, count in dict_count.items():
                    self.feature_counts[f].update(count)

    def _binarize(self, X: pd.DataFrame, *, is_sparse: bool) -> pd.DataFrame | sparse.csr_matrix:
        if is_sparse:
            matrix = sparse.csr_matrix(utils.pandas.sparse_frame_to_coo(X))
            matrix.data = matrix.data > self.true_threshold
            return matrix
        return X > self.true_threshold

    def _feature_log_prob(self, columns: pd.Index) -> pd.DataFrame:
        """Compute log probabilities of input features.

        Parameters
        ----------
        columns
            List of input features.

        Returns
        -------
            Log probabilities of input features.

        """
        counts = base.from_dict(self.feature_counts)[list(self.class_counts)].T.fillna(0)
        smooth_fc = typing.cast("pd.DataFrame", np.log(counts + self.alpha))
        smooth_cc = typing.cast(
            "pd.DataFrame", np.log(base.from_dict(self.class_counts) + self.alpha * 2)
        )
        return smooth_fc[columns].subtract(smooth_cc.to_numpy())

    def joint_log_likelihood_many(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the joint log likelihood of input features.

        Parameters
        ----------
        X
            Term-frequency or TF-IDF pandas dataframe.

        Returns
        -------
        Input samples joint log likelihood.

        """
        pandas = utils.pandas.import_pandas()
        unknown = [x for x in X.columns if x not in self.feature_counts]
        missing = [x for x in self.feature_counts if x not in X.columns]

        is_sparse = hasattr(X, "sparse")

        if unknown:
            X = X.drop(unknown, axis="columns")

        if missing:
            X[missing] = 0  # type: ignore[index]
            if is_sparse:
                # The new values need to be converted to preserve the sparseness of the dataframe.
                # Input values can be integers or floats, converting all to float preserves the behaviour without the need for complex conversion logic.
                X = X.astype(pandas.SparseDtype(float, 0.0))

        index, columns = X.index, X.columns

        if not self.class_counts or not self.feature_counts:
            return pandas.DataFrame(index=index)

        binary = self._binarize(X, is_sparse=is_sparse)
        flp = self._feature_log_prob(columns)
        neg_p = typing.cast("pd.DataFrame", np.log(1 - np.exp(flp)))
        log_prior = typing.cast("pd.DataFrame", np.log(self.p_class_many()))

        return pandas.DataFrame(
            binary @ (flp - neg_p).T + (log_prior + neg_p.sum(axis=1).T).to_numpy(),
            index=index,
            columns=list(self.class_counts),
            dtype=float,
        )

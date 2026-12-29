from __future__ import annotations

import functools
from collections import defaultdict
from collections.abc import Hashable, Iterable
from typing import Any, cast

from river import metrics, utils


class ConfusionMatrix(metrics.base.MultiClassMetric):
    """Confusion Matrix for binary and multi-class classification.

    Parameters
    ----------
    classes
        The initial set of classes. This is optional and serves only for displaying purposes.

    Examples
    --------
    >>> from river import metrics

    >>> y_true = ['cat', 'ant', 'cat', 'cat', 'ant', 'bird']
    >>> y_pred = ['ant', 'ant', 'cat', 'cat', 'ant', 'cat']

    >>> cm = metrics.ConfusionMatrix()

    >>> for yt, yp in zip(y_true, y_pred):
    ...     cm.update(yt, yp)

    >>> cm
           ant  bird   cat
     ant     2     0     0
    bird     0     0     1
     cat     1     0     2

    >>> cm['bird']['cat']
    1.0

    Notes
    -----
    This confusion matrix is a 2D matrix of shape `(n_classes, n_classes)`, corresponding
    to a single-target (binary and multi-class) classification task.

    Each row represents `true` (actual) class-labels, while each column corresponds
    to the `predicted` class-labels. For example, an entry in position `[1, 2]` means
    that the true class-label is 1, and the predicted class-label is 2 (incorrect prediction).

    This structure is used to keep updated statistics about a single-output classifier's
    performance and to compute multiple evaluation metrics.

    """

    def __init__(self, classes: Iterable[Hashable] | None = None) -> None:
        self._init_classes = set(classes) if classes is not None else set()
        self.sum_row: defaultdict[Hashable, float] = defaultdict(float)
        self.sum_col: defaultdict[Hashable, float] = defaultdict(float)
        self.data: defaultdict[Hashable, defaultdict[Hashable, float]] = defaultdict(
            functools.partial(defaultdict, float)
        )
        self.n_samples = 0
        self.total_weight: float = 0
        self._total_true_positives = 0.0

    def __getitem__(self, key: Hashable) -> defaultdict[Hashable, float]:
        """Syntactic sugar for accessing the counts directly."""
        return self.data[key]

    def update(self, y_true: Hashable, y_pred: Hashable, w: float = 1.0) -> None:
        self.n_samples += 1
        self.data[y_true][y_pred] += w
        self.total_weight += w
        self.sum_row[y_true] += w
        self.sum_col[y_pred] += w
        if y_true == y_pred:
            self._total_true_positives += w

    def revert(self, y_true: Hashable, y_pred: Hashable, w: float = 1.0) -> None:
        self.n_samples -= 1
        # Revert is equal to subtracting so we pass the negative sample_weight (w)
        self.data[y_true][y_pred] -= w
        self.total_weight -= w
        self.sum_row[y_true] -= w
        self.sum_col[y_pred] -= w
        if y_true == y_pred:
            self._total_true_positives -= w

    def _update(self, y_true: Hashable, y_pred: Hashable, w: float) -> None:
        self.data[y_true][y_pred] += w
        self.total_weight += w
        self.sum_row[y_true] += w
        self.sum_col[y_pred] += w

    @property
    def classes(self) -> list[Hashable]:
        return list(
            {c for c, n in self.sum_row.items() if n} | {c for c, n in self.sum_col.items() if n}
        )

    def __repr__(self) -> str:
        classes = sorted(cast("list[Any]", self.classes))
        if not classes:
            return ""

        headers = [""] + list(map(str, classes))
        columns = [headers[1:]]
        for col in classes:
            columns.append([f"{int(self.data[row][col]):,}" for row in classes])

        return utils.pretty.print_table(headers, columns)

    def support(self, label: Hashable) -> float:
        return self.sum_row[label]

    def true_positives(self, label: Hashable) -> float:
        return self.data[label][label]

    def true_negatives(self, label: Hashable) -> float:
        return self.total_true_positives - self.data[label][label]

    def false_positives(self, label: Hashable) -> float:
        return self.sum_col[label] - self.data[label][label]

    def false_negatives(self, label: Hashable) -> float:
        return self.sum_row[label] - self.data[label][label]

    @property
    def total_true_positives(self) -> float:
        return self._total_true_positives

    @property
    def total_true_negatives(self) -> float:
        return sum(self.true_negatives(label) for label in self.classes)

    @property
    def total_false_positives(self) -> float:
        return sum(self.false_positives(label) for label in self.classes)

    @property
    def total_false_negatives(self) -> float:
        return sum(self.false_negatives(label) for label in self.classes)

    @property
    def bigger_is_better(self) -> bool:
        raise NotImplementedError

    def get(self) -> float:
        raise NotImplementedError

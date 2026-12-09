from __future__ import annotations

from collections.abc import Iterator
from operator import itemgetter
from typing import TYPE_CHECKING, Any, cast

from river import base
from river.base.typing import FeatureName

if TYPE_CHECKING:
    from river import compose


class MultiClassEncoder(base.MultiLabelClassifier):
    """Convert a multi-label task into multiclass.

    Assigns a class to each unique combination of labels, and proceeds
    with training the supplied multi-class classifier.

    The transformation is done by converting the label set, which could be seen
    as a binary number, into an integer representing a class. At prediction time,
    the predicted integer is converted back to a binary number which is the
    predicted label set.

    Parameters
    ----------
    model
        The classifier used for learning.

    Examples
    --------
    >>> from river import forest
    >>> from river import metrics
    >>> from river import multioutput
    >>> from river.datasets import synth

    >>> dataset = synth.Logical(seed=42, n_tiles=100)

    >>> model = multioutput.MultiClassEncoder(
    ...     model=forest.ARFClassifier(seed=7)
    ... )

    >>> metric = metrics.multioutput.MicroAverage(metrics.Jaccard())

    >>> for x, y in dataset:
    ...    y_pred = model.predict_one(x)
    ...    y_pred = {k: y_pred.get(k, 0) for k in y}
    ...    metric.update(y, y_pred)
    ...    model.learn_one(x, y)

    >>> metric
    MicroAverage(Jaccard): 95.76%

    """

    def __init__(self, model: base.Classifier | compose.Pipeline):
        super().__init__()
        self.model = model

        self._label_map: dict[tuple[tuple[FeatureName, bool], ...], int] = {}
        self._r_label_map: dict[int, tuple[tuple[FeatureName, bool], ...]] = {}
        self._labels: set[FeatureName] = set()

    def learn_one(self, x: dict[FeatureName, Any], y: dict[FeatureName, bool]) -> None:
        self._labels.update(y.keys())

        aux = tuple(sorted(y.items()))
        if aux not in self._label_map:
            code = len(self._label_map)
            self._label_map[aux] = code
            self._r_label_map[code] = aux

        # Encode
        y_encoded = self._label_map[aux]

        # Update the classifier
        self.model.learn_one(x, y_encoded)

    def predict_proba_one(
        self, x: dict[FeatureName, Any], **kwargs: Any
    ) -> dict[FeatureName, dict[bool, float]]:
        enc_probas = self.model.predict_proba_one(x, **kwargs)

        if not enc_probas:
            return {}

        enc_class, probability = max(enc_probas.items(), key=itemgetter(1))

        return {
            label_id: {
                bool(label_val): probability,
                not bool(label_val): 1 - probability,
            }
            for label_id, label_val in self._r_label_map[cast(int, enc_class)]
        }

    @classmethod
    def _unit_test_params(cls) -> Iterator[dict[str, Any]]:
        from river import tree

        yield {"model": tree.HoeffdingTreeClassifier()}

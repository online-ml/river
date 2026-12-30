from __future__ import annotations

from typing import Any, Generic, TypeVar, cast

from river import base

Label = TypeVar("Label", bound=base.typing.Target)


class NumericAdapter(Generic[Label]):
    def __init__(
        self,
        x: dict[base.typing.FeatureName, Any],
        y: Label,
        sort_features: bool = False,
    ) -> None:
        self.feature_names = list(sorted(cast(Any, x)) if sort_features else x)
        self.features = {feature: index for index, feature in enumerate(self.feature_names)}
        self.labels = {y: 0}
        self.classes = [y]
        self.output_labels = [y]
        self.output_indices = [0]

    def __copy__(self) -> NumericAdapter[Label]:
        adapter = type(self).__new__(type(self))
        adapter.feature_names = self.feature_names.copy()
        adapter.features = self.features.copy()
        adapter.labels = self.labels.copy()
        adapter.classes = self.classes.copy()
        adapter.output_labels = self.output_labels.copy()
        adapter.output_indices = self.output_indices.copy()
        return adapter

    def add_label(self, y: Label) -> tuple[int, bool]:
        try:
            return self.labels[y], False
        except KeyError:
            index = len(self.classes)
            self.classes.append(y)
            self.labels[y] = index
            self.output_labels = sorted(self.classes)
            self.output_indices = [self.labels[label] for label in self.output_labels]
            return index, True

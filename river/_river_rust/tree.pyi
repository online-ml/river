from typing import Any

from river.base.typing import ClfTarget, FeatureName

class NativeHoeffdingTreeClassifier:
    def __init__(
        self,
        n_features: int,
        n_classes: int = 2,
        max_features: int | None = None,
        grace_period: float = 200.0,
        delta: float = 1e-7,
        tau: float = 0.05,
        n_splits: int = 10,
        max_depth: int | None = None,
        split_criterion: str = "info_gain",
        leaf_prediction: str = "nba",
        nb_threshold: float = 0.0,
        min_branch_fraction: float = 0.01,
        max_share_to_split: float = 0.99,
        merit_preprune: bool = True,
        seed: int = 42,
    ) -> None: ...
    def predict_one(self, x: list[float]) -> int: ...
    def predict_proba_one(self, x: list[float]) -> list[float]: ...
    def predict_proba_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        output_labels: list[Any],
        output_indices: list[int],
    ) -> dict[Any, float]: ...
    def predict_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        class_order: list[int],
    ) -> int: ...
    def learn_one(self, x: list[float], y: int, w: float = 1.0) -> None: ...
    def learn_one_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        feature_names: list[FeatureName],
        y: int,
        w: float = 1.0,
    ) -> None: ...
    def n_nodes(self) -> int: ...
    def n_branches(self) -> int: ...
    def n_leaves(self) -> int: ...
    def n_active_leaves(self) -> int: ...
    def height(self) -> int: ...
    def total_weight_seen(self) -> float: ...
    def nodes(self) -> list[tuple[int, float, int, int, list[float], int, bool]]: ...
    def add_features(self, count: int) -> None: ...
    def add_class(self) -> None: ...
    def insert_class(self, index: int, grow: bool) -> None: ...
    def set_mutable_parameters(self, grace_period: float, delta: float, tau: float) -> None: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    def __getnewargs__(self) -> tuple[int, int]: ...

class NativeMondrianTreeClassifier:
    def __init__(self, n_features: int, n_classes: int, seed: int = 0) -> None: ...
    def learn_one_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        feature_names: list[FeatureName],
        y: int,
        iteration: int,
        step: float,
        use_aggregation: bool,
        dirichlet: float,
        split_pure: bool,
        max_nodes: int | None = None,
    ) -> int: ...
    def predict_proba_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        output_labels: list[Any],
        output_indices: list[int],
        dirichlet: float,
        use_aggregation: bool,
    ) -> dict[Any, float]: ...
    def learn_forest(
        self,
        members: tuple[NativeMondrianTreeClassifier, ...],
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        feature_names: list[FeatureName],
        y: int,
        iteration: int,
        step: float,
        use_aggregation: bool,
        dirichlet: float,
        split_pure: bool,
        max_nodes: int | None,
    ) -> None: ...
    def predict_forest(
        self,
        members: tuple[NativeMondrianTreeClassifier, ...],
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        classes: set[ClfTarget],
        label_indices: dict[ClfTarget, int],
        dirichlet: float,
        use_aggregation: bool,
        divisor: float,
    ) -> dict[ClfTarget, float]: ...
    def add_class(self) -> None: ...
    def n_nodes(self) -> int: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    def __getnewargs__(self) -> tuple[int, int]: ...

class NativeMondrianTreeRegressor:
    def __init__(self, n_features: int, seed: int = 0) -> None: ...
    def learn_one_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        feature_names: list[FeatureName],
        y: float,
        iteration: int,
        step: float,
        use_aggregation: bool,
        max_nodes: int | None = None,
    ) -> int: ...
    def predict_mapping(
        self,
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        use_aggregation: bool,
    ) -> float: ...
    def learn_forest(
        self,
        members: tuple[NativeMondrianTreeRegressor, ...],
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        feature_names: list[FeatureName],
        y: float,
        iteration: int,
        step: float,
        use_aggregation: bool,
        max_nodes: int | None,
    ) -> None: ...
    def predict_forest(
        self,
        members: tuple[NativeMondrianTreeRegressor, ...],
        x: dict[FeatureName, Any],
        feature_indices: dict[FeatureName, int],
        use_aggregation: bool,
        divisor: float,
    ) -> float: ...
    def n_nodes(self) -> int: ...
    def __getstate__(self) -> bytes: ...
    def __setstate__(self, state: bytes) -> None: ...
    def __getnewargs__(self) -> tuple[int]: ...

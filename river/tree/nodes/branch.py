from __future__ import annotations

import abc
import math
import typing

from ..base import Branch

if typing.TYPE_CHECKING:
    from river.base.typing import FeatureName
    from river.tree.nodes.leaf import HTLeaf
    from river.tree.nodes.sgt_nodes import SGTLeaf
    from river.tree.utils import Features


class DTBranch(Branch):
    depth: int
    feature: FeatureName
    children: list[DecisionNode]

    def __init__(
        self, stats: typing.Any, *children: DecisionNode, **attributes: typing.Any
    ) -> None:
        super().__init__(*children)
        # The number of branches can increase in runtime
        self.children = list(self.children)

        self.stats = stats
        self.__dict__.update(attributes)

    if typing.TYPE_CHECKING:

        def walk(self, x: Features, until_leaf: bool = True) -> typing.Iterator[DecisionNode]: ...

        def most_common_path(self) -> tuple[int, DecisionNode]: ...
        def iter_leaves(self) -> typing.Iterator[HTLeaf | SGTLeaf]: ...

    @property
    def total_weight(self) -> float:
        return sum(child.total_weight for child in self.children if child is not None)

    @abc.abstractmethod
    def branch_no(self, x: Features) -> int:
        pass

    def next(self, x: Features) -> DecisionNode:
        return self.children[self.branch_no(x)]

    def _traverse_with_parent(
        self, x: Features, until_leaf: bool = True
    ) -> tuple[DecisionNode, DTBranch | None]:
        node: DecisionNode = self
        parent = None
        while isinstance(node, DTBranch):
            try:
                child = node.next(x)
            except KeyError:
                if not until_leaf:
                    break
                _, child = node.most_common_path()
            parent, node = node, child
        return node, parent

    def traverse(self, x: Features, until_leaf: bool = True) -> DecisionNode:
        return self._traverse_with_parent(x, until_leaf)[0]

    @abc.abstractmethod
    def max_branches(self) -> int:
        pass

    @abc.abstractmethod
    def repr_branch(self, index: int, shorten: bool = False) -> str:
        """Return a string representation of the test performed in the branch at `index`.

        Parameters
        ----------
        index
            The branch index.
        shorten
            If True, return a shortened version of the performed test.
        """
        pass


class NumericBinaryBranch(DTBranch):
    def __init__(
        self,
        stats: typing.Any,
        feature: FeatureName,
        threshold: float,
        depth: int,
        left: DecisionNode,
        right: DecisionNode,
        **attributes: typing.Any,
    ) -> None:
        super().__init__(stats, left, right, **attributes)
        self.feature = feature
        self.threshold = threshold
        self.depth = depth

    def branch_no(self, x: Features) -> int:
        if x[self.feature] <= self.threshold:
            return 0
        return 1

    def max_branches(self) -> int:
        return 2

    def most_common_path(self) -> tuple[int, DecisionNode]:
        left, right = self.children

        if left.total_weight < right.total_weight:
            return 1, right
        return 0, left

    def repr_branch(self, index: int, shorten: bool = False) -> str:
        if shorten:
            if index == 0:
                return f"≤ {round(self.threshold, 4)}"
            return f"> {round(self.threshold, 4)}"
        else:
            if index == 0:
                return f"{self.feature} ≤ {self.threshold}"
            return f"{self.feature} > {self.threshold}"

    @property
    def repr_split(self) -> str:
        return f"{self.feature} ≤ {self.threshold}"


class NominalBinaryBranch(DTBranch):
    def __init__(
        self,
        stats: typing.Any,
        feature: FeatureName,
        value: typing.Hashable,
        depth: int,
        left: DecisionNode,
        right: DecisionNode,
        **attributes: typing.Any,
    ) -> None:
        super().__init__(stats, left, right, **attributes)
        self.feature = feature
        self.value = value
        self.depth = depth

    def branch_no(self, x: Features) -> int:
        if x[self.feature] == self.value:
            return 0
        return 1

    def max_branches(self) -> int:
        return 2

    def most_common_path(self) -> tuple[int, DecisionNode]:
        left, right = self.children

        if left.total_weight < right.total_weight:
            return 1, right
        return 0, left

    def repr_branch(self, index: int, shorten: bool = False) -> str:
        if shorten:
            if index == 0:
                return str(self.value)
            else:
                return f"not {self.value}"
        else:
            if index == 0:
                return f"{self.feature} = {self.value}"
            return f"{self.feature} ≠ {self.value}"

    @property
    def repr_split(self) -> str:
        return f"{self.feature} {{=, ≠}} {self.value}"


class NumericMultiwayBranch(DTBranch):
    def __init__(
        self,
        stats: typing.Any,
        feature: FeatureName,
        radius_and_slots: tuple[float, typing.Sequence[int]],
        depth: int,
        *children: DecisionNode,
        **attributes: typing.Any,
    ) -> None:
        super().__init__(stats, *children, **attributes)

        self.feature = feature
        self.radius, slot_ids = radius_and_slots
        self.depth = depth

        # Controls the branch mapping
        self._mapping = {s: i for i, s in enumerate(slot_ids)}
        self._r_mapping = {i: s for s, i in self._mapping.items()}

    def branch_no(self, x: Features) -> int:
        slot = math.floor(x[self.feature] / self.radius)

        return self._mapping[slot]

    def max_branches(self) -> int:
        return -1

    def most_common_path(self) -> tuple[int, DecisionNode]:
        # Get the most traversed path
        pos = max(range(len(self.children)), key=lambda i: self.children[i].total_weight)

        return pos, self.children[pos]

    def add_child(self, feature_val: typing.Any, child: DecisionNode) -> None:
        slot = math.floor(feature_val / self.radius)

        self._mapping[slot] = len(self.children)
        self._r_mapping[len(self.children)] = slot
        self.children.append(child)

    def repr_branch(self, index: int, shorten: bool = False) -> str:
        lower = self._r_mapping[index] * self.radius
        upper = lower + self.radius

        if shorten:
            return f"[{round(lower, 4)}, {round(upper, 4)})"

        return f"{lower} ≤ {self.feature} < {upper}"

    @property
    def repr_split(self) -> str:
        return f"{self.feature} ÷ {self.radius}"


class NominalMultiwayBranch(DTBranch):
    def __init__(
        self,
        stats: typing.Any,
        feature: FeatureName,
        feature_values: typing.Sequence[typing.Hashable],
        depth: int,
        *children: DecisionNode,
        **attributes: typing.Any,
    ) -> None:
        super().__init__(stats, *children, **attributes)
        self.feature = feature
        self.depth = depth

        # Controls the branch mapping
        self._mapping = {feat_v: i for i, feat_v in enumerate(feature_values)}
        self._r_mapping = {i: feat_v for feat_v, i in self._mapping.items()}

    def branch_no(self, x: Features) -> int:
        return self._mapping[x[self.feature]]

    def max_branches(self) -> int:
        return -1

    def most_common_path(self) -> tuple[int, DecisionNode]:
        # Get the most traversed path
        pos = max(range(len(self.children)), key=lambda i: self.children[i].total_weight)

        return pos, self.children[pos]

    def add_child(self, feature_val: typing.Any, child: DecisionNode) -> None:
        self._mapping[feature_val] = len(self.children)
        self._r_mapping[len(self.children)] = feature_val
        self.children.append(child)

    def repr_branch(self, index: int, shorten: bool = False) -> str:
        feat_val = self._r_mapping[index]

        if shorten:
            return str(feat_val)

        return f"{self.feature} = {feat_val}"

    @property
    def repr_split(self) -> str:
        return f"{self.feature} in {set(self._mapping.keys())}"


if typing.TYPE_CHECKING:
    DecisionNode: typing.TypeAlias = DTBranch | HTLeaf | SGTLeaf
    MultiwayBranch: typing.TypeAlias = NumericMultiwayBranch | NominalMultiwayBranch

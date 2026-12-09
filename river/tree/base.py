"""Generic branches and leaves for decision trees.

This module defines generic branch and leaf implementations. These should be used in River by each
tree-based model. Using these classes makes the code more DRY. The only exception for not doing so
would be for performance, whereby a tree-based model uses a bespoke implementation.

This module defines a bunch of methods to ease the manipulation and diagnostic of trees. Its
intention is to provide utilities for walking over a tree and visualizing it.

"""

from __future__ import annotations

import abc
import typing
from collections import defaultdict, deque
from collections.abc import Sequence
from xml.etree import ElementTree as ET

from river import base, utils

if typing.TYPE_CHECKING:
    import pandas as pd

    from river.tree.utils import Features

__all__ = ["Branch", "Leaf"]


class Branch(base.Base, abc.ABC):
    """A generic tree branch.

    Parameters
    ----------
    children
        Child branches and/or leaves.

    """

    def __init__(self, *children: Branch | Leaf) -> None:
        self.children: Sequence[Branch | Leaf] = children

    @abc.abstractmethod
    def next(self, x: Features) -> Branch | Leaf:
        """Move to the next node down the tree."""

    @abc.abstractmethod
    def most_common_path(self) -> tuple[int, Leaf | Branch]:
        """Return a tuple with the branch index and the child node related to the most
        traversed path.

        Used in case the split feature is missing from an instance.
        """
        pass

    @property
    @abc.abstractmethod
    def repr_split(self) -> str:
        """String representation of the split."""

    def walk(self, x: Features, until_leaf: bool = True) -> typing.Iterable[Branch | Leaf]:
        """Iterate over the nodes of the path induced by x."""
        yield self
        try:
            yield from self.next(x).walk(x, until_leaf)
        except KeyError:
            if until_leaf:
                _, node = self.most_common_path()
                yield node
                yield from node.walk(x, until_leaf)

    def traverse(self, x: Features, until_leaf: bool = True) -> Branch | Leaf:
        """Return the leaf corresponding to the given input."""
        for node in self.walk(x, until_leaf):
            pass
        return node

    @property
    def n_nodes(self) -> int:
        """Number of descendants, including thyself."""
        return 1 + sum(child.n_nodes for child in self.children)

    @property
    def n_branches(self) -> int:
        """Number of branches, including thyself."""
        return 1 + sum(child.n_branches for child in self.children)

    @property
    def n_leaves(self) -> int:
        """Number of leaves."""
        return sum(child.n_leaves for child in self.children)

    @property
    def height(self) -> int:
        """Distance to the deepest descendant."""
        return 1 + max(child.height for child in self.children)

    def iter_dfs(self) -> typing.Iterator[Branch | Leaf]:
        """Iterate over nodes in depth-first order."""
        yield self
        for child in self.children:
            yield from child.iter_dfs()

    def iter_bfs(self) -> typing.Iterator[Branch | Leaf]:
        """Iterate over nodes in breadth-first order."""
        queue: deque[Branch | Leaf] = deque([self])

        while queue:
            node = queue.popleft()
            yield node
            if isinstance(node, Branch):
                queue.extend(node.children)

    def iter_leaves(self) -> typing.Iterator[Leaf]:
        """Iterate over leaves from the left-most one to the right-most one."""
        for child in self.children:
            yield from child.iter_leaves()

    def iter_branches(self) -> typing.Iterator[Branch]:
        """Iterate over branches in depth-first order."""
        yield self
        for child in self.children:
            yield from child.iter_branches()

    def iter_edges(self) -> typing.Iterator[tuple[Branch, Branch | Leaf]]:
        """Iterate over edges in depth-first order."""
        for child in self.children:
            yield self, child
            yield from child.iter_edges()

    def to_dataframe(self) -> pd.DataFrame:
        """Build a DataFrame containing one record for each node."""
        pd = utils.pandas.import_pandas()
        node_ids: defaultdict[typing.Hashable, int] = defaultdict(lambda: len(node_ids))
        nodes = []

        queue: deque[tuple[Branch | Leaf, Branch | None, int]] = deque([(self, None, 0)])

        while queue:
            node, parent, depth = queue.popleft()
            nodes.append(
                {
                    "node": node_ids[id(node)],
                    "parent": node_ids[id(parent)] if parent else pd.NA,
                    "is_leaf": isinstance(node, Leaf),
                    "depth": depth,
                    **{k: v for k, v in node.__dict__.items() if k != "children"},
                }
            )
            if isinstance(node, Branch):
                for child in node.children:
                    queue.append((child, node, depth + 1))

        return pd.DataFrame.from_records(nodes).set_index("node")

    def _repr_html_(self) -> str:
        from river.tree import viz

        div = viz.tree_to_html(self)
        return f"<div>{ET.tostring(div, encoding='unicode')}<style scoped>{viz.CSS}</style></div>"


class Leaf(base.Base):
    """A generic tree node.

    Parameters
    ----------
    kwargs
        Each provided keyword argument is stored in the leaf as an attribute.

    """

    def __init__(self, **kwargs: typing.Any) -> None:
        self.__dict__.update(kwargs)

    def walk(self, x: Features, until_leaf: bool = True) -> typing.Iterator[Branch | Leaf]:  # noqa
        yield self

    @abc.abstractmethod
    def __repr__(self) -> str:
        """Return a string representation for visualization purposes."""

    @property
    def n_nodes(self) -> int:
        return 1

    @property
    def n_branches(self) -> int:
        return 0

    @property
    def n_leaves(self) -> int:
        return 1

    @property
    def height(self) -> int:
        return 1

    def iter_dfs(self) -> typing.Iterator[Branch | Leaf]:
        yield self

    def iter_leaves(self) -> typing.Iterator[Leaf]:
        yield self

    def iter_branches(self) -> typing.Iterator[Branch]:  # noqa
        yield from ()

    def iter_edges(self) -> typing.Iterator[tuple[Branch, Branch | Leaf]]:  # noqa
        yield from ()

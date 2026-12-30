from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

_Node = TypeVar("_Node", bound=Hashable)


def label_reachable(
    nodes: Iterable[_Node], neighbors: Callable[[_Node], Iterable[_Node]]
) -> dict[_Node, int]:
    labels: dict[_Node, int] = {}
    next_label = 0
    for node in nodes:
        if node in labels:
            continue
        pending = deque([node])
        labels[node] = next_label
        while pending:
            for neighbor in neighbors(pending.popleft()):
                if neighbor not in labels:
                    labels[neighbor] = next_label
                    pending.append(neighbor)
        next_label += 1
    return labels

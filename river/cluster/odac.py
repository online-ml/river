from __future__ import annotations

import collections
import itertools
import math
import typing
from collections.abc import Iterator, Mapping, Sequence

from river import base, stats
from river.base.typing import FeatureName

if typing.TYPE_CHECKING:
    from graphviz import Digraph

_Features = Mapping[typing.Any, float | None]
_Pair = tuple[FeatureName, FeatureName]


class ODAC(base.Clusterer):
    """The Online Divisive-Agglomerative Clustering (ODAC)[^1] aims at continuously maintaining
    a hierarchical cluster structure from evolving time series data streams.

    The distance between time-series a and b is given by `rnomc(a, b) = sqrt((1 - corr(a, b)) / 2)`,
    where `corr(a, b)` is the Pearson Correlation coefficient. If the cluster has only one time-series,
    the diameter is given by the time-series variance. The cluster's diameter is given by the largest
    distance between the cluster's time-series.

    ODAC continuously monitors the evolution of diameters, only of the leaves, and splits or merges them
    by gathering more data or reacting to concept drift - a confidence level from the Hoeffding bound
    supports such changes.

    So, the split operator, where the Hoeffding bound is applied, occurs when the difference between
    the largest distance (diameter) and the second largest difference is greater than a constant.
    Furthermore, the merge operator checks if one of the cluster's children has a diameter bigger
    than their parent - applying the Hoeffding bound again.

    Parameters
    ----------
    confidence_level
        The confidence level that user wants to work.
    n_min
        Number of minimum observations to gather before checking whether or not
        clusters must be split or merged.
    tau
        Threshold below which a split will be forced to break ties.

    Attributes
    ----------
    structure_changed : bool
        This variable is true when the structure changed, produced by splitting or aggregation.

    Examples
    --------
    >>> from river import cluster
    >>> from river.datasets import synth

    >>> model = cluster.ODAC()

    >>> dataset = synth.FriedmanDrift(drift_type='gra', position=(150, 200), seed=42)

    >>> for i, (x, _) in enumerate(dataset.take(500)):
    ...     model.learn_one(x)
    ...     if model.structure_changed:
    ...         print(f"Structure changed at observation {i + 1}")
    Structure changed at observation 1
    Structure changed at observation 100
    Structure changed at observation 200
    Structure changed at observation 300

    >>> print(model.render_ascii())
    ROOT d1=0.79 d2=0.76 [NOT ACTIVE]
    ├── CH1_LVL_1 d1=0.74 d2=0.72 [NOT ACTIVE]
    │   ├── CH1_LVL_2 d1=0.08 [3]
    │   └── CH2_LVL_2 d1=0.73 [2, 4]
    └── CH2_LVL_1 d1=0.81 d2=0.78 [NOT ACTIVE]
        ├── CH1_LVL_2 d1=0.73 d2=0.67 [NOT ACTIVE]
        │   ├── CH1_LVL_3 d1=0.72 [0, 9]
        │   └── CH2_LVL_3 d1=0.08 [1]
        └── CH2_LVL_2 d1=0.74 d2=0.73 [NOT ACTIVE]
            ├── CH1_LVL_3 d1=0.71 [5, 6]
            └── CH2_LVL_3 d1=0.71 [7, 8]

    You can access some properties of the clustering model directly:

    >>> model.n_clusters
    11

    >>> model.n_active_clusters
    6

    >>> model.height
    3

    These properties are also available in a summarized form:

    >>> model.summary
    {'n_clusters': 11, 'n_active_clusters': 6, 'height': 3}

    References
    ----------
    [^1]: P. P. Rodrigues, J. Gama and J. Pedroso, "Hierarchical Clustering of Time-Series Data Streams" in IEEE Transactions
    on Knowledge and Data Engineering, vol. 20, no. 5, pp. 615-627, May 2008, doi: 10.1109/TKDE.2007.190727.

    """

    def __init__(self, confidence_level: float = 0.9, n_min: int = 100, tau: float = 0.1) -> None:
        if not (confidence_level > 0.0 and confidence_level < 1.0):
            raise ValueError("confidence_level must be between 0 and 1.")
        if not n_min > 0:
            raise ValueError("n_min must be greater than 1.")
        if not tau > 0.0:
            raise ValueError("tau must be greater than 0.")

        self._root_node = ODACCluster("ROOT")
        self.confidence_level = confidence_level
        self.n_min = n_min
        self.tau = tau

        self._update_timer: int = n_min
        self._n_observations: int = 0
        self._is_init = False

        self._structure_changed = False

    @property
    def n_active_clusters(self) -> int:
        return self._count_active_clusters(self._root_node)

    @property
    def n_clusters(self) -> int:
        return self._count_clusters(self._root_node)

    @property
    def height(self) -> int:
        return self._calculate_height(self._root_node)

    @property
    def summary(self) -> dict[str, int]:
        summary = {
            "n_clusters": self.n_clusters,
            "n_active_clusters": self.n_active_clusters,
            "height": self.height,
        }
        return summary

    def _calculate_height(self, node: ODACCluster) -> int:
        if node.children is not None:
            child_heights = [
                self._calculate_height(child)
                for child in [node.children.first, node.children.second]
            ]
            return max(child_heights) + 1
        else:
            return 0

    def _count_clusters(self, node: ODACCluster) -> int:
        count = 1
        if node.children is not None:
            for child in [node.children.first, node.children.second]:
                count += self._count_clusters(child)
        return count

    def _count_active_clusters(self, node: ODACCluster) -> int:
        if node.active:
            return 1
        elif node.children is not None:
            return sum(
                self._count_active_clusters(child)
                for child in [node.children.first, node.children.second]
            )
        else:
            return 0

    def _find_all_active_clusters(self, node: ODACCluster) -> Iterator[ODACCluster]:
        if node.active:
            yield node
        elif node.children is not None:
            for child in [node.children.first, node.children.second]:
                yield from self._find_all_active_clusters(child)

    def learn_one(self, x: _Features) -> None:
        # If x is empty, do nothing
        if not x:
            return

        if self._structure_changed:
            self._structure_changed = False

        if not self._is_init:
            # Initialize the first cluster which is the ROOT cluster
            self._root_node(list(x.keys()))
            self._structure_changed = True
            self._is_init = True

        # Update the total observations received
        self._n_observations += 1

        # Split control
        self._update_timer -= 1

        # For each active cluster update the statistics and time to time verify if
        # the cluster needs to merge or expand
        for leaf in self._find_all_active_clusters(self._root_node):
            # For safety
            if not leaf.active:
                continue

            # Update statistics
            leaf.update_statistics(x)

            # Time to time approach
            if self._update_timer == 0:
                # Calculate all the crucial variables to the next procedure
                leaf.calculate_coefficients(confidence_level=self.confidence_level)

                if leaf.test_aggregate() or leaf.test_split(tau=self.tau):
                    # Put the flag change_detected to true to indicate to the user that the structure changed
                    self._structure_changed = True

        # Reset the timer
        if self._update_timer == 0:
            self._update_timer = self.n_min

    # This algorithm does not predict anything. It builds a hierarchical cluster's structure
    def predict_one(self, x: _Features) -> typing.NoReturn:
        """Raise an error.

        This algorithm does not predict anything. It builds a hierarchical cluster's structure.

        Parameters
        ----------
        x
            A dictionary of features.

        """
        raise NotImplementedError()

    def render_ascii(self, n_decimal_places: int = 2) -> str:
        """Render the hierarchical cluster's structure in text format.

        Parameters
        ----------
        n_decimal_places
            The number of decimal places that user wants to view in distances of each active cluster
            in the hierarchical cluster's structure.

        """
        if not (n_decimal_places > 0 and n_decimal_places < 10):
            raise ValueError("n_decimal_places must be between 1 and 9.")

        return self._root_node.design_structure(n_decimal_places).rstrip("\n")

    def draw(  # type: ignore[no-any-unimported]
        self,
        max_depth: int | None = None,
        show_clusters_info: Sequence[str] = ("timeseries_names", "d1", "d2", "e"),
        n_decimal_places: int = 2,
    ) -> Digraph:
        """Draw the hierarchical cluster's structure as a Graphviz graph.

        Parameters
        ----------
        max_depth
            The maximum depth of the tree to display.
        show_clusters_info
            List of cluster information to show. Valid options are:
            - "timeseries_indexes": Shows the indexes of the timeseries in the cluster.
            - "timeseries_names": Shows the names of the timeseries in the cluster.
            - "name": Shows the cluster's name.
            - "d1": Shows the d1 (the largest distance in the cluster).
            - "d2": Shows the d2 (the second largest distance in the cluster).
            - "e": Shows the error bound.
        n_decimal_places
            The number of decimal places to show for numerical values.

        """
        if not (n_decimal_places > 0 and n_decimal_places < 10):
            raise ValueError("n_decimal_places must be between 1 and 9.")

        try:
            import graphviz
        except ImportError as e:
            raise ValueError("You have to install graphviz to use the draw method.") from e

        node_ids = itertools.count()

        dot = graphviz.Digraph(
            graph_attr={"splines": "ortho", "forcelabels": "true", "overlap": "false"},
            node_attr={
                "shape": "box",
                "penwidth": "1.2",
                "fontname": "trebuchet",
                "fontsize": "11",
                "margin": "0.1,0.0",
            },
            edge_attr={"penwidth": "0.6", "center": "true", "fontsize": "7  "},
        )

        name_to_index = {name: index for index, name in enumerate(self._root_node.timeseries_names)}

        def iterate(node: ODACCluster, parent_node: str | None = None, depth: int = 0) -> None:
            if max_depth is not None and depth > max_depth:
                return

            node_n = str(next(node_ids))
            lines: list[str] = []
            if "name" in show_clusters_info:
                lines.append(node.name)
            if "timeseries_indexes" in show_clusters_info:
                indices = [
                    name_to_index[name] for name in node.timeseries_names if name in name_to_index
                ]
                lines.append(str(indices))
            if "timeseries_names" in show_clusters_info:
                lines.append(str(node.timeseries_names))
            if "d1" in show_clusters_info:
                lines.append(
                    f"d1={node.d1:.{n_decimal_places}f}"
                    if node.d1 is not None
                    else "d1=<Not calculated>"
                )
            if "d2" in show_clusters_info and node.d2 is not None:
                lines.append(f"d2={node.d2:.{n_decimal_places}f}")
            if "e" in show_clusters_info:
                lines.append(f"e={node.e:.{n_decimal_places}f}")
            label = "\n".join(lines)

            # Creates a node with different color to differentiate the active clusters from the non-active
            if node.active:
                dot.node(node_n, label, style="filled", fillcolor="#76b5c5")
            else:
                dot.node(node_n, label, style="filled", fillcolor="#f2f2f2")

            if parent_node is not None:
                dot.edge(parent_node, node_n)

            if node.children is not None:
                iterate(node=node.children.first, parent_node=node_n, depth=depth + 1)
                iterate(node.children.second, parent_node=node_n, depth=depth + 1)

        iterate(node=self._root_node)

        return dot

    @property
    def structure_changed(self) -> bool:
        return self._structure_changed


class ODACCluster(base.Base):
    """Cluster class for representing individual clusters."""

    # Constructor method for Cluster class
    def __init__(self, name: str, parent: ODACCluster | None = None) -> None:
        self.name = name
        self.parent: ODACCluster | None = parent
        self.active = True
        self.children: ODACChildren | None = None

        self.timeseries_names: list[FeatureName] = []
        self._statistics: dict[_Pair, stats.PearsonCorr] | stats.Var | None = None

        self.d1: float | None = None
        self.d2: float | None = None
        self.e: float = 0
        self.d0: float | None = None
        self.avg: float | None = None

        self.pivot_0: _Pair | None = None
        self.pivot_1: _Pair | None = None
        self.pivot_2: _Pair | None = None

        self.n = 0

    # Method to design the structure of the cluster tree
    def design_structure(self, decimal_places: int = 2) -> str:
        pre_0 = "    "
        pre_1 = "│   "
        pre_2 = "├── "
        pre_3 = "└── "
        node = self
        prefix = (
            pre_2
            if node.parent is not None
            and (node.parent.children is None or id(node) != id(node.parent.children.second))
            else pre_3
        )
        while node.parent is not None and node.parent.parent is not None:
            if node.parent.parent.children is None or id(node.parent) != id(
                node.parent.parent.children.second
            ):
                prefix = pre_1 + prefix
            else:
                prefix = pre_0 + prefix
            node = node.parent

        if self.d1 is not None:
            r_d1 = f"{self.d1:.{decimal_places}f}"
        else:
            r_d1 = "<Not calculated>"

        if self.d2 is not None:
            r_d2 = f" d2={self.d2:.{decimal_places}f}"
        else:
            r_d2 = ""

        if self.parent is None:
            representation = f"{self.name} d1={r_d1}{r_d2}"
        else:
            representation = f"{prefix}{self.name} d1={r_d1}{r_d2}"

        if self.active is True:
            return representation + f" {self.timeseries_names}\n"
        else:
            representation += " [NOT ACTIVE]\n"
        # Do the structure recursively
        if self.children is not None:
            for child in [self.children.first, self.children.second]:
                representation += child.design_structure(decimal_places)
        return representation

    def __str__(self) -> str:
        return self.design_structure()

    def __repr__(self) -> str:
        return self.design_structure()

    def _init_stats(
        self,
    ) -> dict[_Pair, stats.PearsonCorr] | stats.Var:
        return (
            collections.defaultdict(
                stats.PearsonCorr,
                {
                    (k1, k2): stats.PearsonCorr()
                    for k1, k2 in itertools.combinations(self.timeseries_names, 2)
                },
            )
            if len(self.timeseries_names) > 1
            else stats.Var()
        )

    # TODO: not sure if this is the best design
    def __call__(self, ts_names: list[FeatureName]) -> None:
        """Associate the time-series into the cluster and initiates the statistics."""
        self.timeseries_names = sorted(
            ts_names, key=lambda name: typing.cast(base.typing.SupportsComparison, name)
        )
        self._statistics = self._init_stats()

    def update_statistics(self, x: _Features) -> None:
        statistics = self._statistics
        if isinstance(statistics, dict):
            for (k1, k2), item in statistics.items():
                first, second = x.get(k1), x.get(k2)
                if first is not None and second is not None:
                    item.update(float(first), float(second))
        elif statistics is not None:
            value = x.get(self.timeseries_names[0])
            if value is not None:
                statistics.update(float(value))
        self.n += 1

    def _calculate_rnomc_dict(self) -> dict[_Pair, float]:
        statistics = self._statistics
        assert isinstance(statistics, dict)
        return {pair: math.sqrt(abs((1 - corr.get()) / 2.0)) for pair, corr in statistics.items()}

    # Method to calculate coefficients for splitting or aggregation
    def calculate_coefficients(self, confidence_level: float) -> None:
        statistics = self._statistics
        if isinstance(statistics, dict):
            # Get the rnomc values
            rnomc_dict = self._calculate_rnomc_dict()

            # Get the average distance in the cluster
            self.avg = sum(rnomc_dict.values()) / self.n

            # Get the minimum distance and the pivot associated in the cluster
            self.pivot_0, self.d0 = min(rnomc_dict.items(), key=lambda x: x[1])
            # Get the maximum distance and the pivot associated in the cluster
            self.pivot_1, self.d1 = max(rnomc_dict.items(), key=lambda x: x[1])

            # Get the second maximum distance and the pivot associated in the cluster
            remaining = {k: v for k, v in rnomc_dict.items() if k != self.pivot_1}

            if len(remaining) > 0:
                self.pivot_2, self.d2 = max(remaining.items(), key=lambda x: x[1])
            else:
                self.pivot_2 = self.d2 = None
        elif statistics is not None:
            self.d1 = statistics.get()
        # Calculate the Hoeffding bound in the cluster
        self.e = math.sqrt(math.log(1 / confidence_level) / (2 * self.n))

    def _split_this_cluster(
        self, pivot_1: FeatureName, pivot_2: FeatureName, rnormc_dict: dict[_Pair, float]
    ) -> None:
        """Expand into two clusters."""

        def distance(first: FeatureName, second: FeatureName) -> float:
            pair = first, second
            return rnormc_dict[pair] if pair in rnormc_dict else rnormc_dict.get((second, first), 0)

        pivot_set = {pivot_1, pivot_2}
        pivot_1_list = [pivot_1]
        pivot_2_list = [pivot_2]

        # For each time-series in the cluster we need to find the closest pivot, to then associate with it
        for ts_name in self.timeseries_names:
            if ts_name not in pivot_set:
                if distance(pivot_1, ts_name) < distance(pivot_2, ts_name):
                    pivot_1_list.append(ts_name)
                else:
                    pivot_2_list.append(ts_name)

        new_name = "1" if self.name == "ROOT" else str(int(self.name.split("_")[-1]) + 1)

        # Create the two new clusters. The children of this cluster
        cluster_child_1 = ODACCluster("CH1_LVL_" + new_name, parent=self)
        cluster_child_1(pivot_1_list)

        cluster_child_2 = ODACCluster("CH2_LVL_" + new_name, parent=self)
        cluster_child_2(pivot_2_list)

        self.children = ODACChildren(cluster_child_1, cluster_child_2)

        # Set the active flag to false. Since this cluster is not an active cluster anymore.
        self.active = False

        # Reset some attributes
        self.avg = self.d0 = None
        self.pivot_0 = self.pivot_1 = self.pivot_2 = None
        self._statistics = None

    # Method that proceeds to merge on this cluster
    def _aggregate_this_cluster(self) -> None:
        # Reset statistics
        self._statistics = self._init_stats()

        # Put the active flag to true. Since this cluster is an active cluster once again.
        self.active = True
        # Delete and disassociate the children.
        if self.children is not None:
            self.children.reset_parent()
            self.children = None
        # Reset the number of observations in this cluster
        self.n = 0

    def test_split(self, tau: float) -> bool:
        d0, d1, d2, avg, pivot = self.d0, self.d1, self.d2, self.avg, self.pivot_1
        if d0 is None or d1 is None or d2 is None or avg is None or pivot is None:
            return False
        if (d1 - d2 > self.e or tau > self.e) and (d1 - d0) * abs(d1 + d0 - 2 * avg) > self.e:
            self._split_this_cluster(pivot[0], pivot[1], self._calculate_rnomc_dict())
            return True
        return False

    def test_aggregate(self) -> bool:
        parent = self.parent
        if parent is not None and parent.d1 is not None and self.d1 is not None:
            if self.d1 - parent.d1 > max(parent.e, self.e):
                parent._aggregate_this_cluster()
                return True
        return False


class ODACChildren(base.Base):
    """Children class representing child clusters."""

    def __init__(self, first: ODACCluster, second: ODACCluster) -> None:
        self.first = first
        self.second = second

    def reset_parent(self) -> None:
        self.first.parent = None
        self.second.parent = None

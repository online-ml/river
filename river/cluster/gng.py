from __future__ import annotations

import collections.abc
import math
import typing

import numpy as np

from river import base
from river.__version__ import __version__
from river.utils.math import mahalanobis_distance

__all__ = ["GNG"]


def _is_finite_number(val: typing.Any) -> bool:
    if val is None:
        return False
    return math.isfinite(float(val))


def _sort_feature_keys(keys: collections.abc.Iterable[typing.Any]) -> list[typing.Any]:
    key_list = list(keys)
    has_target = False
    regular_keys = []
    for k in key_list:
        if k == "__target__":
            has_target = True
        else:
            regular_keys.append(k)
    try:
        ordered = sorted(regular_keys)
    except TypeError:
        ordered = sorted(regular_keys, key=lambda k: (type(k).__name__, str(k)))
    if has_target:
        ordered.append("__target__")
    return ordered


class _Edge:
    """Undirected topological edge connecting two GNG units."""

    __slots__ = ("p0", "p1", "age")

    def __init__(self, p0: _Unit, p1: _Unit, age: int = 0):
        self.p0 = p0
        self.p1 = p1
        self.age = age


class _Unit:
    """Neuron/prototype unit in a Growing Neural Gas graph."""

    __slots__ = ("id", "w", "error", "neighbors", "slot")

    def __init__(self, unit_id: int, w: np.ndarray, slot: int = 0):
        self.id = unit_id
        self.w = np.array(w, dtype=np.float64)
        self.error = 0.0
        self.neighbors: list[_Edge] = []
        self.slot = slot

    def add_neighbor(self, other: _Unit) -> None:
        edge = _Edge(self, other)
        self.neighbors.append(edge)
        other.neighbors.append(edge)

    def search_edge(self, other: _Unit) -> _Edge | None:
        for edge in self.neighbors:
            if edge.p1 is other or edge.p0 is other:
                return edge
        return None

    def update_ages(self) -> None:
        for edge in self.neighbors:
            edge.age += 1

    def purge_edges(self, max_age: int) -> None:
        i = 0
        while i < len(self.neighbors):
            edge = self.neighbors[i]
            if edge.age >= max_age:
                self.neighbors.pop(i)
                other = edge.p1 if edge.p0 is self else edge.p0
                if edge in other.neighbors:
                    other.neighbors.remove(edge)
            else:
                i += 1

    def remove_neighbor(self, other: _Unit) -> None:
        # Fritzke (1995) Step 8d: undirected graph — remove edge from both endpoints
        self.neighbors = [e for e in self.neighbors if not (e.p0 is other or e.p1 is other)]
        other.neighbors = [e for e in other.neighbors if not (e.p0 is self or e.p1 is self)]

    def get_neighborhood(self) -> list[_Unit]:
        return [e.p0 if e.p0 is not self else e.p1 for e in self.neighbors]


class GNG(base.Clusterer):
    """Growing Neural Gas (GNG) incremental topology learner.

    Growing Neural Gas [^1] learns an undirected topological graph of prototype units
    that adapts incrementally to the data distribution, inserting new units in regions
    of highest accumulated error and pruning aged edges and isolated units.

    Parameters
    ----------
    eps_b
        Learning rate for moving the winning unit `s1` towards the input signal.
    eps_n
        Learning rate for moving the direct topological neighbors of `s1` towards the input.
    max_age
        Maximum age of an edge. Edges reaching `age >= max_age` are removed.
    lambda_
        Number of samples between insertions of a new unit.
    alpha
        Error reduction factor applied to the highest-error unit `q` and its worst neighbor `f`
        upon inserting a new unit.
    d
        Global multiplicative error decay factor applied to all units after each step.
    max_nodes
        Optional maximum number of units in the graph. If `None`, the graph grows unbounded.
    dist_metric
        Distance metric used to compare vectors: `"euclidean"` or `"mahalanobis"`.
    inv_cov
        Precision matrix (inverse covariance) as a 2D `numpy.ndarray` when
        `dist_metric="mahalanobis"`.
    distance_func
        Optional custom callable `(a: np.ndarray, b: np.ndarray) -> float` overriding
        `dist_metric`.

    Attributes
    ----------
    n_samples_seen : int
        Total number of input signals processed.
    n_prototypes_created : int
        Number of interpolated units created via the `lambda_` insertion rule.

    Examples
    --------
    >>> from river import cluster
    >>> gng = cluster.GNG(lambda_=5, max_age=50)
    >>> for i in range(20):
    ...     x = {"x": float(i % 2) * 10.0, "y": float(i % 2) * 10.0}
    ...     gng.learn_one(x)
    >>> gng.n_clusters >= 2
    True
    >>> isinstance(gng.predict_one({"x": 0.0, "y": 0.0}), int)
    True

    References
    ----------
    [^1]: Fritzke, B. (1995). A growing neural gas network learns topologies.
          Advances in Neural Information Processing Systems 7 (NIPS 1994), pp. 625-632.

    """

    def __init__(
        self,
        eps_b: float = 0.2,
        eps_n: float = 0.006,
        max_age: int = 200,
        lambda_: int = 5,
        alpha: float = 0.5,
        d: float = 0.995,
        max_nodes: int | None = None,
        dist_metric: str = "euclidean",
        inv_cov: np.ndarray | None = None,
        distance_func: collections.abc.Callable | None = None,
    ):
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.max_age = max_age
        self.lambda_ = lambda_
        self.alpha = alpha
        self.d = d
        self.max_nodes = max_nodes
        self.dist_metric = dist_metric
        self.inv_cov = inv_cov
        self.distance_func = distance_func

        self._units: list[_Unit] = []
        self._W: np.ndarray = np.empty((64, 0), dtype=np.float64)
        self._errs: np.ndarray = np.empty(64, dtype=np.float64)
        self._features: list | None = None
        self._feature_set: set = set()
        self._next_id: int = 0
        self.n_samples_seen: int = 0
        self.n_prototypes_created: int = 0

    def _ensure_cap(self, n_req: int, dim: int) -> None:
        n_cur = len(self._units)
        if n_cur == 0 or self._W.shape[1] == 0:
            cap = max(64, n_req * 2)
            self._W = np.empty((cap, dim), dtype=np.float64)
            self._errs = np.empty(cap, dtype=np.float64)
        elif dim != self._W.shape[1]:
            cap = max(self._W.shape[0], n_req * 2, 64)
            new_W = np.zeros((cap, dim), dtype=np.float64)
            copy_dim = min(dim, self._W.shape[1])
            new_W[:n_cur, :copy_dim] = self._W[:n_cur, :copy_dim]
            self._W = new_W
            if n_req > self._errs.shape[0]:
                new_E = np.empty(cap, dtype=np.float64)
                new_E[:n_cur] = self._errs[:n_cur]
                self._errs = new_E
            for i, u in enumerate(self._units):
                u.w = self._W[i]
        elif n_req > self._W.shape[0]:
            cap = max(self._W.shape[0] * 2, n_req)
            new_W = np.empty((cap, dim), dtype=np.float64)
            new_W[:n_cur] = self._W[:n_cur]
            self._W = new_W
            new_E = np.empty(cap, dtype=np.float64)
            new_E[:n_cur] = self._errs[:n_cur]
            self._errs = new_E
            for i, u in enumerate(self._units):
                u.w = self._W[i]

    def _new_unit(self, w: np.ndarray, slot: int = 0) -> _Unit:
        unit = _Unit(self._next_id, w, slot=slot)
        self._next_id += 1
        return unit

    def _dist(self, w1: np.ndarray, w2: np.ndarray) -> float:
        if self.distance_func is not None:
            return float(self.distance_func(w1, w2))
        if self.dist_metric.lower() == "euclidean" or self.inv_cov is None:
            diff = w1 - w2
            return float(np.sqrt(np.maximum(0.0, np.dot(diff, diff))))
        return mahalanobis_distance(w1, w2, self.inv_cov)

    def _dict_to_array(self, x: dict, allow_new_features: bool = True) -> np.ndarray:
        if self._features is None:
            if not allow_new_features:
                return np.array([float(x[k]) for k in _sort_feature_keys(x)], dtype=np.float64)
            self._features = _sort_feature_keys(x)
            self._feature_set = set(self._features)
        elif allow_new_features:
            new_keys = _sort_feature_keys(k for k in x if k not in self._feature_set)
            if new_keys:
                self._features.extend(new_keys)
                self._feature_set.update(new_keys)
                n_u = len(self._units)
                if n_u > 0:
                    self._ensure_cap(n_u, len(self._features))
        return np.array([float(x.get(k, 0.0)) for k in self._features], dtype=np.float64)

    def learn_array(self, pattern: np.ndarray | collections.abc.Sequence[float]) -> GNG:
        """Update the GNG topology with a 1D numeric vector."""
        vec = np.array(pattern, dtype=np.float64)
        if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
            return self
        self.n_samples_seen += 1
        n_u = len(self._units)
        dim = vec.shape[0]
        if n_u < 2:
            if n_u == 1 and np.array_equal(self._units[0].w, vec):
                return self
            self._ensure_cap(n_u + 1, dim)
            unit = self._new_unit(vec, slot=n_u)
            self._W[n_u] = unit.w
            unit.w = self._W[n_u]
            self._errs[n_u] = 0.0
            self._units.append(unit)
            return self

        is_eucl = self.dist_metric.lower() == "euclidean" or self.inv_cov is None
        can_vec = (
            n_u > 16
            and self.distance_func is None
            and dim == self._W.shape[1]
            and (is_eucl or isinstance(self.inv_cov, np.ndarray))
        )

        if not can_vec:
            d0 = self._dist(self._units[0].w, vec)
            d1 = self._dist(self._units[1].w, vec)
            if d0 <= d1:
                first, second = self._units[0], self._units[1]
                d_first, d_second = d0, d1
            else:
                first, second = self._units[1], self._units[0]
                d_first, d_second = d1, d0

            for j in range(2, n_u):
                dj = self._dist(self._units[j].w, vec)
                if dj < d_first:
                    second = first
                    d_second = d_first
                    first = self._units[j]
                    d_first = dj
                elif dj < d_second:
                    second = self._units[j]
                    d_second = dj
        else:
            # Vectorized filter + exact IEEE-754 scalar refinement on top candidates
            diffs = self._W[:n_u] - vec
            if is_eucl or self.inv_cov is None:
                dsq_approx = np.einsum("ij,ij->i", diffs, diffs)
            else:
                dsq_approx = np.einsum("ij,ij->i", diffs @ self.inv_cov, diffs)

            second_dsq = float(np.partition(dsq_approx, 1)[1])
            tol = max(1e-9, abs(second_dsq) * 1e-9)
            cand_idx = np.flatnonzero(dsq_approx <= second_dsq + tol)
            if len(cand_idx) < 2:
                cand_idx = np.argsort(dsq_approx, kind="mergesort")[:4]

            i0, i1 = int(cand_idx[0]), int(cand_idx[1])
            d0 = self._dist(self._units[i0].w, vec)
            d1 = self._dist(self._units[i1].w, vec)
            if d0 <= d1:
                first, second = self._units[i0], self._units[i1]
                d_first, d_second = d0, d1
            else:
                first, second = self._units[i1], self._units[i0]
                d_first, d_second = d1, d0

            for k in range(2, len(cand_idx)):
                idx_k = int(cand_idx[k])
                dj = self._dist(self._units[idx_k].w, vec)
                if dj < d_first:
                    second = first
                    d_second = d_first
                    first = self._units[idx_k]
                    d_first = dj
                elif dj < d_second:
                    second = self._units[idx_k]
                    d_second = dj

        s1, s2 = first, second

        # 1. Increment age of all edges emanating from s1
        s1.update_ages()

        # 2. Accumulate local error in s1
        self._errs[s1.slot] += d_first

        # 3. Move s1 and its direct topological neighbors
        s1.w += self.eps_b * (vec - s1.w)
        for neighbor in s1.get_neighborhood():
            neighbor.w += self.eps_n * (vec - neighbor.w)

        # 4. Connect s1 and s2 (or reset age to 0)
        edge = s1.search_edge(s2)
        if edge is None:
            s1.add_neighbor(s2)
        else:
            edge.age = 0

        # 5 & 6. Purge expired edges on s1 and compact isolated units lazily
        if any(e.age >= self.max_age for e in s1.neighbors):
            s1.purge_edges(self.max_age)
            keep_idx = [i for i, u in enumerate(self._units) if u.neighbors]
            if len(keep_idx) != n_u:
                n_keep = len(keep_idx)
                self._W[:n_keep] = self._W[keep_idx]
                self._errs[:n_keep] = self._errs[keep_idx]
                self._units = [self._units[i] for i in keep_idx]
                for i, u in enumerate(self._units):
                    u.slot = i
                    u.w = self._W[i]
                n_u = n_keep

        # 7. Insert a new unit every lambda_ samples
        if (
            self.n_samples_seen % self.lambda_ == 0
            and n_u > 0
            and (self.max_nodes is None or n_u < self.max_nodes)
        ):
            q_idx = int(np.argmax(self._errs[:n_u]))
            q = self._units[q_idx]
            nbrs = q.get_neighborhood()
            if nbrs:
                f = nbrs[0]
                f_err = self._errs[f.slot]
                for nb in nbrs[1:]:
                    nb_err = self._errs[nb.slot]
                    if nb_err > f_err:
                        f = nb
                        f_err = nb_err
                r_w = 0.5 * (q.w + f.w)
                self._ensure_cap(n_u + 1, dim)
                r = self._new_unit(r_w, slot=n_u)
                r.add_neighbor(q)
                r.add_neighbor(f)
                q.remove_neighbor(f)

                self._errs[q.slot] *= self.alpha
                self._errs[f.slot] *= self.alpha
                self._W[n_u] = r.w
                r.w = self._W[n_u]
                self._errs[n_u] = self._errs[q.slot]
                self._units.append(r)
                n_u += 1
                self.n_prototypes_created += 1

        # 8. Decay all error variables
        self._errs[:n_u] *= self.d

        return self

    def learn_one(self, x: dict) -> None:
        if not x:
            return
        for v in x.values():
            if not _is_finite_number(v):
                return
        self.learn_array(self._dict_to_array(x, allow_new_features=True))

    def predict_one(self, x: dict) -> int:
        n_u = len(self._units)
        if n_u == 0:
            return 0
        for v in x.values():
            if not _is_finite_number(v):
                return self._units[0].id
        vec = self._dict_to_array(x, allow_new_features=False)
        if vec.size == 0:
            return self._units[0].id
        is_eucl = self.dist_metric.lower() == "euclidean" or self.inv_cov is None
        if (
            n_u > 16
            and self.distance_func is None
            and vec.shape[0] == self._W.shape[1]
            and (is_eucl or isinstance(self.inv_cov, np.ndarray))
        ):
            diffs = self._W[:n_u] - vec
            if is_eucl or self.inv_cov is None:
                dsq_approx = np.einsum("ij,ij->i", diffs, diffs)
            else:
                dsq_approx = np.einsum("ij,ij->i", diffs @ self.inv_cov, diffs)
            min_dsq = float(np.min(dsq_approx))
            tol = max(1e-9, abs(min_dsq) * 1e-9)
            cand_idx = np.flatnonzero(dsq_approx <= min_dsq + tol)
            if len(cand_idx) > 0:
                i0 = int(cand_idx[0])
                best_id = self._units[i0].id
                best_dist = self._dist(self._units[i0].w, vec)
                for k in range(1, len(cand_idx)):
                    ik = int(cand_idx[k])
                    dist = self._dist(self._units[ik].w, vec)
                    if dist < best_dist:
                        best_dist = dist
                        best_id = self._units[ik].id
                return best_id

        best_id = self._units[0].id
        best_dist = self._dist(self._units[0].w, vec)
        for u in self._units[1:]:
            dist = self._dist(u.w, vec)
            if dist < best_dist:
                best_dist = dist
                best_id = u.id
        return best_id

    @property
    def n_clusters(self) -> int:
        return len(self._units)

    @property
    def prototypes_array(self) -> np.ndarray:
        """Dense 2D `numpy.ndarray` of current unit weight vectors."""
        n_u = len(self._units)
        if n_u == 0:
            d = len(self._features) if self._features is not None else 0
            return np.zeros((0, d), dtype=np.float64)
        return self._W[:n_u].copy()

    @property
    def centers(self) -> dict[int, dict]:
        """Dictionary mapping unit IDs to their prototype positions as feature dicts."""
        if not self._units:
            return {}
        keys = self._features if self._features is not None else list(range(len(self._units[0].w)))
        return {u.id: {k: float(u.w[i]) for i, k in enumerate(keys)} for u in self._units}

    def __getstate__(self) -> dict:
        n_u = len(self._units)
        dim = self._W.shape[1] if n_u > 0 else 0
        edges: list[tuple[int, int, int]] = []
        edge_to_idx: dict[_Edge, int] = {}
        unit_neighbor_edges: list[list[int]] = []
        for u in self._units:
            nbr_indices: list[int] = []
            for e in u.neighbors:
                e_idx = edge_to_idx.get(e)
                if e_idx is None:
                    e_idx = len(edges)
                    edge_to_idx[e] = e_idx
                    edges.append((int(e.p0.slot), int(e.p1.slot), int(e.age)))
                nbr_indices.append(e_idx)
            unit_neighbor_edges.append(nbr_indices)

        state = {k: v for k, v in self.__dict__.items() if k not in ("_units", "_W", "_errs")}
        state["_river_version"] = __version__
        state["_W_active"] = self._W[:n_u].copy() if n_u > 0 else np.empty((0, 0), dtype=np.float64)
        state["_errs_active"] = (
            self._errs[:n_u].copy() if n_u > 0 else np.empty(0, dtype=np.float64)
        )
        state["_dim"] = dim
        state["_unit_ids"] = [int(u.id) for u in self._units]
        state["_edges"] = edges
        state["_unit_neighbor_edges"] = unit_neighbor_edges
        return state

    def __setstate__(self, state: dict) -> None:
        state = state.copy()
        w_active = state.pop("_W_active", None)
        errs_active = state.pop("_errs_active", None)
        dim = state.pop("_dim", 0)
        unit_ids = state.pop("_unit_ids", ())
        edges_raw = state.pop("_edges", ())
        unit_neighbor_edges = state.pop("_unit_neighbor_edges", ())

        super().__setstate__(state)
        self._units = []
        n_u = len(unit_ids)
        if n_u > 0 and w_active is not None and errs_active is not None:
            cap = max(64, n_u * 2)
            self._W = np.empty((cap, dim), dtype=np.float64)
            self._errs = np.empty(cap, dtype=np.float64)
            self._W[:n_u] = w_active
            self._errs[:n_u] = errs_active
            for i, uid in enumerate(unit_ids):
                u = _Unit(uid, self._W[i], slot=i)
                u.w = self._W[i]
                u.error = float(self._errs[i])
                self._units.append(u)
            reconstructed_edges = [
                _Edge(self._units[p0_slot], self._units[p1_slot], age=age)
                for p0_slot, p1_slot, age in edges_raw
            ]
            for i, nbr_indices in enumerate(unit_neighbor_edges):
                self._units[i].neighbors = [reconstructed_edges[e_idx] for e_idx in nbr_indices]
        else:
            self._W = np.empty((64, 0), dtype=np.float64)
            self._errs = np.empty(64, dtype=np.float64)

    def __deepcopy__(self, memo: dict[int, typing.Any]) -> GNG:
        new_gng = GNG(
            eps_b=self.eps_b,
            eps_n=self.eps_n,
            max_age=self.max_age,
            lambda_=self.lambda_,
            alpha=self.alpha,
            d=self.d,
            max_nodes=self.max_nodes,
            dist_metric=self.dist_metric,
            inv_cov=self.inv_cov,
            distance_func=self.distance_func,
        )
        memo[id(self)] = new_gng
        new_gng._features = list(self._features) if self._features is not None else None
        new_gng._feature_set = set(self._feature_set)
        new_gng._next_id = self._next_id
        new_gng.n_samples_seen = self.n_samples_seen
        new_gng.n_prototypes_created = self.n_prototypes_created

        # 1. Clone units preserving order and contiguous buffer views
        unit_map: dict[_Unit, _Unit] = {}
        n_u = len(self._units)
        if n_u > 0:
            dim = self._W.shape[1]
            new_gng._ensure_cap(n_u, dim)
            new_gng._W[:n_u] = self._W[:n_u]
            new_gng._errs[:n_u] = self._errs[:n_u]
        for i, u in enumerate(self._units):
            u.error = float(self._errs[i])
            new_u = _Unit(u.id, new_gng._W[i], slot=i)
            new_u.w = new_gng._W[i]
            new_u.error = u.error
            unit_map[u] = new_u
            new_gng._units.append(new_u)

        # 2. Reconstruct undirected edges preserving ages and per-unit neighbor order
        edge_map: dict[_Edge, _Edge] = {}
        for u in self._units:
            for e in u.neighbors:
                if e not in edge_map:
                    new_p0 = unit_map.get(e.p0)
                    new_p1 = unit_map.get(e.p1)
                    if new_p0 is not None and new_p1 is not None:
                        edge_map[e] = _Edge(new_p0, new_p1, age=e.age)

        for u in self._units:
            new_u = unit_map[u]
            for e in u.neighbors:
                new_e = edge_map.get(e)
                if new_e is not None:
                    new_u.neighbors.append(new_e)

        return new_gng

    @classmethod
    def _unit_test_params(cls) -> collections.abc.Iterator[dict[str, typing.Any]]:
        yield {"lambda_": 5, "max_age": 50}
